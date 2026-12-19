#!/usr/bin/env python3
import argparse
import glob
import io
import json
import mimetypes
import os
import random
import re
import sys
import time
from collections import deque
from pathlib import Path
from typing import (Any, BinaryIO, Callable, Deque, Dict, List, NamedTuple,
                    Optional, TextIO, Tuple)

from vodpublish import (EARLIEST_DATE, STATE_FILE, VIDEO_URL, Video,
                        find_uploads, get_credentials, get_video, load_state,
                        parse_upload_title)

import googleapiclient.discovery
import requests
from google.auth.transport.requests import AuthorizedSession
from tdvutil.argparse import CheckFile

# NOTE: This uses the same OAuth client and cached token as vodpublish, so see
# the notes there about setting that up. The "youtube" scope it asks for
# covers uploading, too.
#
# We talk the resumable upload protocol ourselves rather than going through
# googleapiclient, since that's the only way to pick an upload back up after
# the script has been stopped, or to throttle how fast it goes.
#
# https://developers.google.com/youtube/v3/guides/using_resumable_upload_protocol

UPLOAD_URL = "https://www.googleapis.com/upload/youtube/v3/videos"

# Where we remember uploads that are in progress, so we can resume them, and
# the ones we've finished, so we don't do them again.
UPLOAD_STATE_FILE = Path("youtube_uploads.json")

# Same as what vodpublish ends up setting them to anyway
UPLOAD_PRIVACY = "unlisted"

# How fast to upload, unless told otherwise, so as not to hog the whole
# connection
UPLOAD_RATE = "15Mbit"

# Youtube's limit on title length
MAX_TITLE_LEN = 100

# How many times in a row to retry a failing upload before giving up on it.
# Any progress at all resets the count.
MAX_RETRIES = 10
MAX_BACKOFF = 120.0

# How much of the file to hand over at a time. Smaller makes for smoother
# throttling and progress, at the cost of a bit more overhead.
READ_SIZE = 64 * 1024

# When throttled, how many seconds' worth of data we let through in one go
BURST_SECS = 0.25

# How far back to look when working out the current upload speed
RATE_WINDOW = 20.0

# (connect, read) timeouts for talking to youtube
TIMEOUT = (30, 300)

# Responses that are worth waiting a bit and trying again on
RETRY_STATUSES = {429, 500, 502, 503, 504}

# Errors meaning nothing else is going to upload either (out of quota, bad
# credentials), so there's no point carrying on with the rest of the files
FATAL_REASONS = {
    "quotaExceeded",
    "uploadLimitExceeded",
    "dailyLimitExceeded",
    "insufficientPermissions",
}

# Speeds like "2.5MB/s", "20Mbit/s", "500k". Big B is bytes, little b is bits.
RATE_RE = re.compile(
    r"^(?P<num>\d+(?:\.\d*)?|\.\d+)\s*(?P<prefix>[kKmMgG]?)"
    r"(?P<unit>B|B/s|Bps|bytes?|bytes?/s|b|b/s|bps|bits?|bits?/s)?$")
RATE_PREFIXES = {"": 1, "k": 1e3, "m": 1e6, "g": 1e9}


STALE_UPLOAD_NOTE = ("the half-finished video it left on the channel will need deleting,"
                     " or vodpublish will find two copies")


class UploadError(Exception):
    pass


# Worth waiting a bit and having another go
class RetryableError(UploadError):
    pass


# Not worth trying any more files
class FatalUploadError(UploadError):
    pass


# The upload session went away (they expire after about a week), so we have
# to start that file over from scratch
class SessionGone(Exception):
    pass


# A video file named on the command line. The title is what we upload it as,
# which is just the filename, so that vodpublish can find it again later.
class VodFile(NamedTuple):
    path: Path
    title: str
    date: str
    part: int
    size: int
    mtime_ns: int


# What we remember about one file's upload. The size and mtime are so we can
# tell if the file changed underneath an upload, in which case resuming it
# would make a mess.
class Upload(NamedTuple):
    size: int
    mtime_ns: int
    session_uri: str = ""
    video_id: str = ""


def human_size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1000:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.2f} {unit}"
        n /= 1000

    return f"{n:.2f} TB"


def human_duration(secs: float) -> str:
    secs = int(secs)
    if secs >= 3600:
        return f"{secs // 3600}:{secs // 60 % 60:02d}:{secs % 60:02d}"

    return f"{secs // 60}:{secs % 60:02d}"


def load_uploads(statefile: Path) -> Dict[str, Upload]:
    if not statefile.exists():
        return {}

    raw = json.loads(statefile.read_text(encoding="utf-8"))
    return {name: Upload(**u) for name, u in raw.items()}


# This gets written in the middle of uploads, which is exactly when people hit
# ^C, so go via a temp file to make sure we never leave half a file behind.
def save_uploads(statefile: Path, uploads: Dict[str, Upload]) -> None:
    raw = {name: u._asdict() for name, u in uploads.items()}
    tmp = statefile.with_name(statefile.name + ".tmp")
    tmp.write_text(json.dumps(raw, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, statefile)


# Expand any wildcards ourselves, since the Windows shells won't do it for us
def expand_args(args: List[str]) -> Tuple[List[Path], int]:
    paths: List[Path] = []
    bad = 0

    for arg in args:
        if not Path(arg).exists() and glob.has_magic(arg):
            matches = sorted(glob.glob(arg))
            if not matches:
                print(f"ERROR: nothing matches {arg}", file=sys.stderr)
                bad += 1
            paths.extend(Path(m) for m in matches)
        else:
            paths.append(Path(arg))

    return paths, bad


# Turn the command line into the list of videos we're being asked about,
# oldest first, complaining about anything that doesn't look right.
def collect_files(args: List[str]) -> Tuple[List[VodFile], int]:
    paths, bad = expand_args(args)
    seen = set()
    vods: List[VodFile] = []

    for path in paths:
        if not path.is_file():
            print(f"ERROR: {path}: no such file", file=sys.stderr)
            bad += 1
            continue

        # same file named twice (by overlapping wildcards, say) is fine
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)

        parsed = parse_upload_title(path.stem)
        if parsed is None:
            print(f"ERROR: {path}: doesn't look like a VOD (expected a name like"
                  " 'JonathanOng YYYY-MM-DD vNNNNNNNNNN.mp4')", file=sys.stderr)
            bad += 1
            continue

        title = path.stem
        if len(title) > MAX_TITLE_LEN or "<" in title or ">" in title:
            print(f"ERROR: {path}: name won't work as a youtube title (too long,"
                  " or has a < or > in it)", file=sys.stderr)
            bad += 1
            continue

        st = path.stat()
        if st.st_size == 0:
            print(f"ERROR: {path}: file is empty", file=sys.stderr)
            bad += 1
            continue

        vods.append(VodFile(path=path, title=title, date=parsed[0], part=parsed[1],
                            size=st.st_size, mtime_ns=st.st_mtime_ns))

    # vodpublish tells a stream's videos apart by date and part number alone,
    # so two files that only differ in some other way (trimmed and untrimmed,
    # say) would leave it unable to tell which is which.
    by_key: Dict[Tuple[str, int], List[VodFile]] = {}
    for vod in vods:
        by_key.setdefault((vod.date, vod.part), []).append(vod)

    good = []
    for (date, part), group in by_key.items():
        if len(group) > 1:
            print(f"ERROR: {len(group)} files are all {date} part {part}, not sure which"
                  f" one to upload: {', '.join(str(v.path) for v in group)}",
                  file=sys.stderr)
            bad += len(group)
            continue

        good.extend(group)

    return sorted(good, key=lambda v: (v.date, v.part)), bad


# Make up an exception for a response we weren't expecting, of whichever kind
# says what we should do about it.
def error_for(resp: requests.Response) -> UploadError:
    reason = ""
    message = resp.text.strip()[:500] or str(resp.reason)

    try:
        err = resp.json()["error"]
        message = err.get("message", message)
        reason = (err.get("errors") or [{}])[0].get("reason", "")
    except (ValueError, KeyError, TypeError, AttributeError, IndexError):
        pass

    text = f"HTTP {resp.status_code}: {message}" + (f" ({reason})" if reason else "")

    if reason in FATAL_REASONS or resp.status_code == 401:
        return FatalUploadError(text)
    if resp.status_code in RETRY_STATUSES:
        return RetryableError(text)

    return UploadError(text)


def uploaded_video(resp: requests.Response) -> Dict[str, Any]:
    video: Dict[str, Any] = resp.json()
    if not video.get("id"):
        raise UploadError(f"upload finished, but youtube didn't say what video it made:"
                          f" {resp.text[:500]}")

    return video


# Smooths out how fast we hand data over. A token bucket, more or less.
class RateLimiter:
    def __init__(self, rate: float):
        self.rate = rate
        self.allowance = 0.0
        self.last = time.monotonic()

    def wait(self, nbytes: int) -> None:
        now = time.monotonic()
        self.allowance = min(self.allowance + (now - self.last) * self.rate,
                             self.rate * BURST_SECS)
        self.last = now

        self.allowance -= nbytes
        if self.allowance < 0:
            time.sleep(-self.allowance / self.rate)


# Keeps the user up to date on how an upload is going. On a terminal that's a
# line that updates in place; otherwise, the occasional line of log.
class ProgressMeter:
    def __init__(self, total: int, out: Optional[TextIO] = None):
        self.total = total
        # looked up now rather than as a default, since main replaces it
        self.out = out if out is not None else sys.stdout
        self.tty = self.out.isatty()
        self.interval = 0.5 if self.tty else 60.0
        self.samples: Deque[Tuple[float, int]] = deque()
        self.last_draw = 0.0
        self.width = 0
        self.drawn = False

    # Start counting from somewhere new (after a resume or a retry)
    def restart(self, pos: int) -> None:
        self.samples.clear()
        self.update(pos, force=True)

    def update(self, pos: int, force: bool = False) -> None:
        now = time.monotonic()
        self.samples.append((now, pos))
        while len(self.samples) > 2 and now - self.samples[0][0] > RATE_WINDOW:
            self.samples.popleft()

        if force or now - self.last_draw >= self.interval:
            self.last_draw = now
            self.draw(pos)

    def rate(self) -> Optional[float]:
        (t0, p0), (t1, p1) = self.samples[0], self.samples[-1]
        if t1 - t0 < 1.0:
            return None

        return (p1 - p0) / (t1 - t0)

    def draw(self, pos: int) -> None:
        line = (f"    {100 * pos / self.total:5.1f}%  {human_size(pos)}"
                f" of {human_size(self.total)}")

        rate = self.rate()
        if rate is not None:
            line += f"  {human_size(rate)}/s"
            if rate > 0:
                line += f"  {human_duration((self.total - pos) / rate)} left"

        if self.tty:
            self.width = max(self.width, len(line))
            self.out.write("\r" + line.ljust(self.width))
            self.out.flush()
            self.drawn = True
        else:
            print(line, file=self.out)

    # Finish off the in-place line, so that whatever gets printed next doesn't
    # land on top of it
    def end(self) -> None:
        if self.drawn:
            self.out.write("\n")
            self.out.flush()
            self.drawn = False
            self.width = 0


# What we hand to requests as the body of an upload. Reads the file a bit at a
# time, so we get to throttle it and keep track of how far along we are.
class FileSender:
    def __init__(self, f: BinaryIO, length: int, limiter: Optional[RateLimiter],
                 progress: Callable[[int], None]):
        self.f = f
        self.length = length
        self.limiter = limiter
        self.progress = progress
        self.sent = 0

    def __len__(self) -> int:
        return self.length

    def read(self, n: int = -1) -> bytes:
        remaining = self.length - self.sent
        if remaining <= 0:
            return b""

        n = READ_SIZE if n is None or n < 0 else min(n, READ_SIZE)
        n = min(n, remaining)

        if self.limiter is not None:
            self.limiter.wait(n)

        data = self.f.read(n)
        if not data:
            raise UploadError("file got shorter while we were uploading it")

        self.sent += len(data)
        self.progress(self.sent)
        return data


# Ask youtube to start an upload, which gets us the URI we send the file to.
# The video's metadata gets set here, at the start, and can't change after.
def start_session(session: requests.Session, vod: VodFile,
                  metadata: Dict[str, Any]) -> str:
    mimetype = mimetypes.guess_type(vod.path.name)[0]
    if not mimetype or not mimetype.startswith("video/"):
        mimetype = "application/octet-stream"

    resp = session.post(
        UPLOAD_URL,
        params={
            "uploadType": "resumable",
            "part": ",".join(metadata.keys()),
            "notifySubscribers": "false",
        },
        json=metadata,
        headers={
            "X-Upload-Content-Length": str(vod.size),
            "X-Upload-Content-Type": mimetype,
        },
        timeout=TIMEOUT,
    )

    if resp.status_code != 200 or not resp.headers.get("Location"):
        raise error_for(resp)

    return resp.headers["Location"]


# Work out where an upload has got to. Returns how many bytes youtube has, and
# the video it made if it has the whole thing.
def check_progress(resp: requests.Response) -> Tuple[int, Optional[Dict[str, Any]]]:
    if resp.status_code in (200, 201):
        return -1, uploaded_video(resp)

    if resp.status_code == 308:
        # "bytes=0-1234", or no header at all if it has nothing yet
        rng = resp.headers.get("Range")
        return (int(rng.rsplit("-", 1)[1]) + 1 if rng else 0), None

    if resp.status_code in (404, 410):
        raise SessionGone()

    raise error_for(resp)


def query_progress(session: requests.Session, uri: str,
                   size: int) -> Tuple[int, Optional[Dict[str, Any]]]:
    resp = session.put(uri, headers={"Content-Range": f"bytes */{size}"}, timeout=TIMEOUT)
    return check_progress(resp)


# Send everything from offset to the end of the file, in one go. If that gets
# interrupted, youtube keeps whatever it got, and we just ask where it got to
# and carry on from there.
def send_from(session: requests.Session, uri: str, vod: VodFile, offset: int,
              limiter: Optional[RateLimiter],
              meter: ProgressMeter) -> Tuple[int, Optional[Dict[str, Any]]]:
    meter.restart(offset)

    with vod.path.open("rb") as f:
        f.seek(offset)
        body = FileSender(f, vod.size - offset, limiter,
                          lambda sent: meter.update(offset + sent))
        resp = session.put(
            uri, data=body,
            headers={"Content-Range": f"bytes {offset}-{vod.size - 1}/{vod.size}"},
            timeout=TIMEOUT)

    return check_progress(resp)


# Upload one file, picking up an earlier attempt at it if there was one.
# Returns the video it turned into.
def upload_file(session: requests.Session, vod: VodFile, metadata: Dict[str, Any],
                uploads: Dict[str, Upload], statefile: Path,
                limiter: Optional[RateLimiter]) -> Dict[str, Any]:
    rec = uploads.get(vod.path.name)
    uri = rec.session_uri if rec is not None and not rec.video_id else ""

    meter = ProgressMeter(vod.size)
    offset: Optional[int] = None    # None means "go and ask"
    video: Optional[Dict[str, Any]] = None
    best = -1
    failures = 0
    fresh = False

    try:
        while video is None:
            try:
                if not uri:
                    uri = start_session(session, vod, metadata)
                    fresh = True
                    offset = 0

                    # Write this down before sending anything, so that if we
                    # get stopped, the next run can pick up where we left off
                    uploads[vod.path.name] = Upload(size=vod.size, mtime_ns=vod.mtime_ns,
                                                    session_uri=uri)
                    save_uploads(statefile, uploads)

                if offset is None:
                    offset, video = query_progress(session, uri, vod.size)
                    if video is not None:
                        break

                if offset > best:
                    best = offset
                    failures = 0

                if offset >= vod.size:
                    raise RetryableError("youtube has the whole file, but hasn't said"
                                         " what video it made yet")

                offset, video = send_from(session, uri, vod, offset, limiter, meter)

                # youtube said it's still missing some, even though we
                # thought we'd sent it all. Go round again from wherever it
                # says it's got to.
                if video is None:
                    meter.end()
                    print(f"    youtube only has {human_size(offset)} so far, carrying on")

            except SessionGone:
                meter.end()
                if fresh:
                    raise UploadError("youtube lost the upload session we just started")

                print("    upload session has expired, starting again from the beginning")
                print(f"    ({STALE_UPLOAD_NOTE})")
                uri = ""
                best = -1

            except (requests.RequestException, RetryableError) as e:
                meter.end()
                failures += 1
                if failures > MAX_RETRIES:
                    raise UploadError(f"giving up after {MAX_RETRIES} retries: {e}")

                delay = min(2.0 ** failures, MAX_BACKOFF) * random.uniform(0.75, 1.25)
                print(f"    upload problem: {e}")
                print(f"    trying again in {delay:.0f} seconds"
                      f" (attempt {failures} of {MAX_RETRIES})")
                time.sleep(delay)
                offset = None

    finally:
        meter.end()

    uploads[vod.path.name] = Upload(size=vod.size, mtime_ns=vod.mtime_ns,
                                    video_id=video["id"])
    save_uploads(statefile, uploads)
    return video


# API uploads don't get the channel's upload defaults applied like ones done
# through the website do, so borrow the settings from a VOD we've already
# published instead, to keep things consistent.
def find_template(yt: Any, published: Dict[str, List[Video]]) -> Optional[Dict[str, Any]]:
    for date in sorted(published, reverse=True)[:3]:
        for video in published[date]:
            try:
                return get_video(yt, video.video_id)
            except RuntimeError:
                continue

    return None


def build_metadata(vod: VodFile, privacy: str,
                   template: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    snippet: Dict[str, Any] = {"title": vod.title}
    status: Dict[str, Any] = {"privacyStatus": privacy, "selfDeclaredMadeForKids": False}

    if template is not None:
        old_snippet = template["snippet"]
        old_status = template.get("status", {})

        for key in ("categoryId", "tags", "defaultLanguage", "defaultAudioLanguage"):
            if key in old_snippet:
                snippet[key] = old_snippet[key]

        for key in ("license", "embeddable", "publicStatsViewable"):
            if key in old_status:
                status[key] = old_status[key]

        # youtube only hands "selfDeclaredMadeForKids" back to the video's
        # owner, so fall back to the derived flag if we didn't get it
        if "selfDeclaredMadeForKids" in old_status:
            status["selfDeclaredMadeForKids"] = old_status["selfDeclaredMadeForKids"]
        elif "madeForKids" in old_status:
            status["selfDeclaredMadeForKids"] = old_status["madeForKids"]

    return {"snippet": snippet, "status": status}


def max_rate(arg_value: str) -> Optional[float]:
    if arg_value.strip().lower() in ("none", "unlimited"):
        return None

    m = RATE_RE.match(arg_value.strip())
    if not m:
        raise argparse.ArgumentTypeError(
            f"{arg_value!r} isn't a speed (try something like 2.5MB/s or 20Mbit/s)")

    rate = float(m.group("num")) * RATE_PREFIXES[m.group("prefix").lower()]

    unit = m.group("unit") or ""
    if unit.startswith("b") and not unit.startswith("byte"):
        rate /= 8

    return rate if rate > 0 else None


def parse_arguments(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Upload VOD files to youtube, skipping the ones that are already"
                    " there, and resuming any upload that got interrupted",
        allow_abbrev=True,
    )

    parser.add_argument(
        "--client-secret",
        default="client_secret.json",
        type=Path,
        action=CheckFile(must_exist=True),
        help="OAuth client secrets file for youtube",
    )

    parser.add_argument(
        "--token-file",
        default=Path("youtube_token.json"),
        type=Path,
        help="where to cache our youtube credentials",
    )

    parser.add_argument(
        "--state-file",
        default=STATE_FILE,
        type=Path,
        help="vodpublish's file remembering which youtube video went with which stream",
    )

    parser.add_argument(
        "--upload-state-file",
        default=UPLOAD_STATE_FILE,
        type=Path,
        help="file remembering uploads in progress and done (default: %(default)s)",
    )

    parser.add_argument(
        "--privacy",
        default=UPLOAD_PRIVACY,
        choices=["private", "unlisted", "public"],
        help="what privacy to upload the videos with (default: %(default)s)."
             " Only takes effect on uploads that haven't already been started.",
    )

    parser.add_argument(
        "--max-rate",
        default=UPLOAD_RATE,
        type=max_rate,
        metavar="SPEED",
        help="maximum upload speed, e.g. 2.5MB/s or 20Mbit/s (B is bytes, b is bits;"
             " a bare number is bytes per second). 0, 'none' or 'unlimited' for no"
             " limit (default: %(default)s)",
    )

    parser.add_argument(
        "--max-uploads",
        default=200,
        type=int,
        help="how far back through the channel uploads to look for ones already there",
    )

    parser.add_argument(
        "--force",
        default=False,
        action="store_true",
        help="upload even files that look like they've already been uploaded",
    )

    parser.add_argument(
        "--go",
        default=False,
        action="store_true",
        help="actually upload things (without this we only show where each file stands)",
    )

    parser.add_argument(
        "files",
        nargs="+",
        metavar="FILE",
        help="video files to upload, oldest first whatever order you list them in."
             f" Files older than {EARLIEST_DATE} are assumed to have been uploaded by"
             " hand, and skipped unless --force is given",
    )

    return parser.parse_args(argv)


def main(argv: List[str]) -> int:
    args = parse_arguments(argv[1:])

    vods, failed = collect_files(args.files)
    if not vods:
        print("No video files to look at, nothing to do")
        return 1 if failed else 0

    uploads = load_uploads(args.upload_state_file)
    published = load_state(args.state_file)

    if not args.go:
        print("DRY RUN -- nothing will actually be uploaded. Use --go to do it for real.\n")

    try:
        creds = get_credentials(args.client_secret, args.token_file)
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    yt = googleapiclient.discovery.build("youtube", "v3", credentials=creds)

    # Don't let a 401 make it try to send the same (by then half-read) file
    # body again -- we keep the token fresh up front instead.
    session = AuthorizedSession(creds, refresh_status_codes=())

    # Only worth listing out the channel's uploads if there's a file we can't
    # account for some other way
    channel: Optional[Dict[str, List[Video]]] = None

    todo: List[VodFile] = []
    to_send = 0
    for vod in vods:
        print(f"{vod.path.name} ({human_size(vod.size)}):")
        rec = uploads.get(vod.path.name)

        if not args.force:
            if rec is not None and rec.video_id:
                print(f"  already uploaded: {VIDEO_URL.format(video_id=rec.video_id)}")
                continue

            if vod.date in published:
                print("  stream has already been published, skipping")
                continue

            if vod.date < EARLIEST_DATE:
                print(f"  from before {EARLIEST_DATE}, so must have been uploaded by hand,"
                      " skipping")
                continue

            # youtube puts a video on the channel as soon as an upload starts,
            # so one of our own unfinished uploads will turn up there too. We
            # know better than the channel about those.
            if rec is None or not rec.session_uri:
                if channel is None:
                    channel = find_uploads(yt, args.max_uploads)

                match = [v for v in channel.get(vod.date, []) if v.part == vod.part]
                if match:
                    print(f"  already on the channel as {match[0].orig_title!r}:"
                          f" {VIDEO_URL.format(video_id=match[0].video_id)}")
                    continue

        elif rec is not None and rec.video_id:
            print(f"  already uploaded ({VIDEO_URL.format(video_id=rec.video_id)}),"
                  " but uploading again anyway")
            del uploads[vod.path.name]
            rec = None

        offset = 0
        if rec is not None and rec.session_uri:
            if (rec.size, rec.mtime_ns) != (vod.size, vod.mtime_ns):
                print("  file has changed since its upload was started, will start over")
                print(f"  ({STALE_UPLOAD_NOTE})")
                del uploads[vod.path.name]
            else:
                try:
                    offset, video = query_progress(session, rec.session_uri, vod.size)
                except SessionGone:
                    print("  earlier upload has expired, will start over")
                    print(f"  ({STALE_UPLOAD_NOTE})")
                    del uploads[vod.path.name]
                except (requests.RequestException, UploadError) as e:
                    print(f"  couldn't check on earlier upload ({e}), will try to resume it")
                else:
                    if video is not None:
                        # finished last time, we just never heard about it
                        uploads[vod.path.name] = Upload(size=vod.size, mtime_ns=vod.mtime_ns,
                                                        video_id=video["id"])
                        if args.go:
                            save_uploads(args.upload_state_file, uploads)
                        print("  already uploaded:"
                              f" {VIDEO_URL.format(video_id=video['id'])}")
                        continue

                    print(f"  partly uploaded ({100 * offset / vod.size:.1f}%,"
                          f" {human_size(offset)}), will resume")
        else:
            print("  not uploaded yet, will upload")

        todo.append(vod)
        to_send += vod.size - offset

    print()
    if not todo:
        print("Nothing to upload")
        return 1 if failed else 0

    speed = f", at most {human_size(args.max_rate)}/s" if args.max_rate else ""
    print(f"{len(todo)} file(s) to upload, {human_size(to_send)} to send{speed}")

    if args.max_rate:
        print(f"That'll take at least {human_duration(to_send / args.max_rate)}")

    if not args.go:
        return 1 if failed else 0

    template = find_template(yt, published)
    if template is not None:
        print("Copying category and audience settings from"
              f" {VIDEO_URL.format(video_id=template['id'])}")
    else:
        print("WARNING: couldn't find a published VOD to copy settings from, using"
              " youtube's defaults", file=sys.stderr)

    limiter = RateLimiter(args.max_rate) if args.max_rate else None
    done: List[Tuple[str, str]] = []

    try:
        for vod in todo:
            print()
            print(f"Uploading {vod.path.name}:")
            metadata = build_metadata(vod, args.privacy, template)

            try:
                uploaded = upload_file(session, vod, metadata, uploads,
                                       args.upload_state_file, limiter)
            except FatalUploadError as e:
                print(f"  ERROR: {e}", file=sys.stderr)
                print("  not going to get any further today, stopping", file=sys.stderr)
                failed += 1
                break
            except (UploadError, OSError) as e:
                print(f"  ERROR: {e}", file=sys.stderr)
                failed += 1
                continue

            url = VIDEO_URL.format(video_id=uploaded["id"])
            print(f"  done: {url}")
            done.append((vod.title, url))

    except KeyboardInterrupt:
        print()
        print("Interrupted! Run this again to pick up where it left off.")
        return 130

    finally:
        if done:
            print()
            print(f"{len(done)} video(s) uploaded (run vodpublish once youtube has"
                  " finished processing them):")
            for title, url in done:
                print(f"  {url}  {title}")

    if failed:
        print(f"{failed} file(s) had problems", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    # make sure our output streams are properly encoded, and keep them line
    # buffered so progress shows up as it happens.
    sys.stdout = io.TextIOWrapper(sys.stdout.detach(), encoding="utf-8", line_buffering=True)
    sys.stderr = io.TextIOWrapper(sys.stderr.detach(), encoding="utf-8", line_buffering=True)

    try:
        sys.exit(main(sys.argv))
    except KeyboardInterrupt:
        print("\nInterrupted!")
        sys.exit(130)
