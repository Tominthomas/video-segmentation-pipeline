# video-segmentation-pipeline spec

This spec says how the repo turns a clip manifest into the silhouette renders that Bagwork serves. [README.md](../README.md) says how to run it, and [MANIFEST.md](MANIFEST.md) describes the manifest. The only thing Bagwork takes from here is a render that meets [the render contract](../README.md#the-render-contract).

The measurements below name clips by a short slug and players by letter. Player A has five wide clips and one close clip.

## Python: clip pipeline

`clips.py build` turns a manifest entry into its renders in `media/clips/<id>/`. Each artifact is rebuilt only when its recipe changes, and `build.json` holds each recipe's hash.

| Artifact | Made by | From |
|---|---|---|
| `source.mp4` | yt-dlp | the url and the fetch window |
| `clip.mp4` | ffmpeg | `source.mp4` at 720p and 30 fps |
| `masks.npz` | `track.py`, SAM 2.1 large, under the SAM slot | `clip.mp4` and each object's prompts |
| `matte.npz` | `matte.py`, MatAnyone 2, under the SAM slot | `source.mp4` and the mystery player's masks |
| `detail.npz` | `detail.py`, SAM 2.1 large, under the SAM slot | `source.mp4`, the players' masks and his detail refines |
| `shape.json` | `detail.py --choose`, only for `"shape": "auto"` | `masks.npz`, the mystery player's object index and the render's frames |
| `qc.json` | `qc.py` | `masks.npz`, prompt frames, trim and any `matte.npz` or `detail.npz` |
| `silhouette.mp4` | `silhouette.py` streaming to ffmpeg | `masks.npz`, `matte.npz` or `detail.npz`, the render spec and, for motion repairs, `clip.mp4` |

`matte.npz` and `detail.npz` hold only the model's output and the crop it ran on. Every rule that turns them into his layer, picks the frames that fall back to `masks.npz`, or flags them in QC runs at render time, so tuning one re-renders in seconds and never re-runs the model. Their recipes take `model_code` in `clips.py`, a hash of the code the step's entry point reaches in the checkout's own modules, with docstrings and comments left out, in place of the scripts' text. A change the step reaches re-runs the model with no version to bump. A rule beside it in the same file that the step never reaches does not. The hash errs toward a re-run: a reached module's other top-level statements count, a plain or star import of a module beside it counts all of that module, and a reached class counts its header and dunder methods. `qc.json` and `silhouette.mp4` take the text of `matte.py` and `detail.py`, which hold those rules. The hash is of `ast.unparse` output, so a Python upgrade that changes how that writes code re-runs every model once.

When a clip has `start` and `end`, `source.mp4` must hold that much video, less at most `LENGTH_TOLERANCE`, 0.25 s. `yt-dlp` and ffmpeg can exit 0 with a short file when the connection drops, so `fetch` measures the file before it becomes `source.mp4`, and stops the build with the length it asked for and the length that arrived. A window that runs past the end of the video stops the same way. The check reads the video stream, because the audio can arrive whole when the video does not. A cached `source.mp4` gets the same check on every run. The other recipes hold its recipe, not its content, so a short one also clears `build.json` and `objects/` before the new fetch. On 2026-12-24, 445 cached windows were at most 0.12 s short.

A clip with one mystery player draws his shape one of three ways, set by `"shape"` in its track spec.

| `"shape"` | His layer | When it wins |
|---|---|---|
| `"matte"` | MatAnyone 2's matte, see [Matting](#matting) | he is large and clear of others |
| `"detail"` | his own SAM pass on a zoomed crop, see [Detail](#detail) | he is small, as in a broadcast's wide angle |
| `"sam"` | his mask in `masks.npz` | either struggles, or neither is installed |

`"auto"`, the default, picks `"detail"` when his median box in `masks.npz` over the render's frames is under 24% of the clip's height and `"matte"` otherwise. Player A's five wide clips measure 18 to 20% and his close clip 40%. Player B's `hou-drive`, whose matte won blind judging, is 26%, and `cle-self-lob`, whose matte lost, is 23%. [Judgments](#judgments) keeps these verdicts as data and scores the threshold against them. `shape.json` keeps the choice and his share of the height. Its recipe takes the `model_code` hash of the code `detail.py`'s `choose_main` reaches, so changing the threshold or how his height is measured chooses again, and tuning another rule does not. A clip draws one of them, never two. A machine that can't run the chosen pass prints why and draws `"sam"`.

### Approve

`clips.py approve` copies `silhouette.mp4` to `$BAGWORK_CONTENT/approved/<id>.mp4` only if `render_problem` returns nothing. `render_problem` is a pure function of ffprobe's JSON, chapters included, and the file's size. It mirrors Bagwork's own upload check, check for check. It tests size, audio, the stream count, chapters and then each tag in the same order, and it words each refusal the same way, so a refusal here reads like the one `bagwork clips add` would print. `verify` runs it on `silhouette.mp4` too, so `build` fails a render that Bagwork would refuse. It does not run on `clip.mp4` or the filter variants, because Bagwork never takes them and `clip.mp4` keeps its audio. When the bagwork check changes, change `RENDER_TAGS`, `MAX_RENDER_BYTES` or `render_problem` to match.

### Prompting

The hoop object's box covers the rim and the net, not the rim alone, so the net shows in the silhouette.

### Tracking model

Tracking and the detail pass use SAM 2.1 large. A comparison on 2026-11-15 built four clips of one player, 123 to 226 frames and 9 or 10 objects each, with small, large and SAM 3.1 from the same prompts, and read the raw masks and the finals frame by frame.

| Model | Tracking time against small | Peak memory | What the frames showed |
|---|---|---|---|
| SAM 2.1 small | 1 | 8.1 GB | on one clip the ball object sat on a defender's forearm from before the shot through the flight |
| SAM 2.1 large | 1.28 to 1.63 | 7.8 to 10.0 GB | followed the real ball there, and kept a shin and a planted toe that small dropped |
| SAM 3.1, tracker only, one object at a time | 7.3 to 8.4 | 8.5 to 9.8 GB | lost the mystery player for 12 frames on one clip and bled another player's mask onto him on another |

His shape differs little between small and large: their masks agree at a median IoU of 0.90 to 0.99 per clip. The ball is where large earns its time. No model drew the frame after a camera flash right, and on the clips drawn by the matte the matte's seed frames changed the final more than the model did. SAM 3.1 ran through a port of its tracker to the Apple GPU. Prompting its objects as one group drew players 35 to 58% too small, so each object ran alone, which is most of its time.

**Weights.** `load_predictor` in `sam.py` pins the Hugging Face commit the weights come from. A finished download of that commit loads with no request, so a slow or dead network can't hold up a run that has the SAM slot, and a new upstream file can't change the masks under the same `TRACK_VERSION`. Without a finished copy, the first run downloads that commit. A change of `MODEL_COMMIT` that changes the weights needs a bump of `TRACK_VERSION`.

### Sharing frames across prompt groups

Objects with different first prompt frames run in separate groups so each group can start tracking forward and backward from its own prompt. SAM resets the objects between groups. Its image encoder sees the same pixels in each group, but the pinned predictor normally keeps features for just the last frame.

On the Apple GPU, when at least two groups need tracking, `track.py` keeps frame features across those resets. It shares one set of position encodings for the fixed grid and keeps no images, which the predictor doesn't read on a hit. The cache lives for one track. Each group still writes its object masks as soon as it finishes. Single-group runs, including a single-object refine, use SAM's usual cache. Both look for a frame [on disk](#frame-features-on-disk) before encoding it.

After loading SAM, the worker estimates free memory from `memory_pressure`. It reserves the larger of 10 GiB and `BAGWORK_MIN_FREE` percent of physical memory, then uses at most 2 GiB of the remainder for feature maps. If there is no room it uses the usual cache. When the maps fill the budget, later frames run through the encoder as before.

On 2026-12-14 the M4 tracked four objects in a 16-frame excerpt of the public replay with SAM 2.1 large. The test placed their earliest prompts on frames 1, 2, 8 and 11. One object had two prompts. In one run per version, encoder calls including warmup fell from 67 to 16 and worker wall time including startup fell from 65.44 s to 26.89 s. All 64 masks matched bit for bit. Both runs shared one slot hold, so the wait for the slot is excluded. This short test has unusually high reuse. It doesn't measure a whole first build.

### Frame features on disk

A prompt fix tracks its object over the whole clip again, on frames SAM has already encoded. `track.py` keeps each frame's feature maps in `~/.cache/bagwork/sam-features`, shared by every worktree, and full tracks, windows and previews read them back. Every run still encodes frame zero as SAM starts. The detail pass doesn't, because its crops change with the player's mask. Only the job that holds the SAM slot runs `track.py` with a model, so the cache has no lock.

**Key.** A clip's folder is named by a hash of `clip.mp4`, the first number in each layer of the loaded weights, the code that `session` in `track.py` reaches, `sam-requirements.txt`, the device and the operating system version. A frame's file is named by a hash of its JPEG. A change to any of them misses.

**File.** Zstd level 1 over byte-shuffled maps, which is lossless and takes 6.14 MB a frame against 10.49 raw. One background thread compresses and writes, with at most two frames waiting. A file is written beside its final name and then renamed. Zstd's checksum turns a damaged file into a miss.

**Space.** `BAGWORK_FEATURE_CACHE_GB` sets the cap, 4 by default, and 0 turns the cache off. Whole clips go, least recently used first, to stay under the cap and to keep 4 GB of disk free. The clip in use is never evicted. When it doesn't fit by itself, the frames already saved stay and the rest are encoded each time. A failed write also ends saving for that run and never fails the track. Space comes back only when a track, window or preview runs, so a disk that fills up between runs needs the folder deleted by hand.

On 2026-12-24 the M4 ran `track.py` over 41 distinct frames of the public replay, with one object and two prompts, before and after this cache. Three alternating pairs, whole process, with the model load included:

| Run | Before | Features on disk |
|---|---|---|
| Track the object again | 45.8 to 47.1 s | 14.2 to 14.3 s |
| Window of 20 frames | 24.8 to 25.4 s | 8.5 to 8.7 s |
| Preview of two prompts | 4.2 to 4.3 s | 2.7 to 3.0 s |

Every mask file, window sheet and preview was byte-identical. Peak memory stayed at 4.0 GB. Saving the features of 40 frames took 244 MB and added about 1% to a first track, over four alternating pairs.

First tracks gain nothing. A replay of 731 past runs with uncompressed features saved 2.6% of all recorded SAM time with a 4 GB cache and 5.4% with 8 GB.

### Tracking memory

SAM's loader decodes the whole clip before tracking and holds each frame as float32, 12 MiB at 1024 by 1024. `track.py` and `detail.py` give the predictor a list that decodes a frame when SAM asks for it. A preview or window then decodes only the frames it uses.

SAM also keeps every tracked frame's object memory, but reads back at most 15 frames. `track.py` drops the rest as it goes. It keeps the frames beside the first prompt, which the backward pass starts from. Tracked masks stay at one bit a pixel from the GPU to `masks.npz`.

On 2026-12-24 the M4 tracked three objects in two prompt groups through all 198 frames of the public replay, one run per version. Peak memory footprint fell from 9.36 to 5.77 GB. Wall time was 364 and 368 s, and every mask file was byte-identical. Assembling `masks.npz` for 11 cached objects, with nothing to track, fell from 2.83 to 0.70 GB.

### Tracking speed

The numbers in this section and under [Window](#window) were measured with SAM 2.1 small, the model then. Large takes 1.28 to 1.63 times as long.

SAM 2.1 small tracks one object at about 0.45 s a frame on an M4, and the GPU is the limit: device use sits at 99% while Python uses about 3% of a core. A benchmark on 2026-11-14 tracked one player through all 210 frames of player A's `den-handles`, alternating five runs of each small variant.

| Variant | Total time, median and range | Masks against today's |
|---|---|---|
| Today, `offload_state_to_cpu=True` | 98.4 s, 97.3 to 100.6 | |
| State kept on the GPU | 98.3 s, 95.2 to 100.1 | identical |
| SAM 2.1 tiny, 3 runs | 90.7 s, 90.2 to 92.8 | median IoU 0.93, 10th percentile 0.85 |

Keeping SAM's state on the GPU changes nothing, because Apple's memory is shared by the CPU and GPU. Tiny saves 8% but moves his edge enough that one frame in ten agrees with small's below 0.85, so tiny was ruled out and the offload stays as it is. Two SAM jobs at once would only split the GPU between them, which is why the SAM slot runs one at a time.

A second benchmark the same day asked whether another number format or Apple's MLX runtime is faster. It used the same clip and player, with five alternating runs of each variant. Today's tracking runs in bfloat16 on PyTorch's Apple GPU backend.

| Variant | Total time, median and range | Masks against today's |
|---|---|---|
| Today, PyTorch bfloat16 | 97.7 s, 96.2 to 102.1 | identical |
| PyTorch float16 | 99.1 s, 95.5 to 103.9 | median IoU 0.996, 10th percentile 0.983 |
| PyTorch float32 | 215.3 s, 209.9 to 223.6 | median IoU 0.996, 10th percentile 0.980 |
| MLX float32, `mlx-sam` 0.2.0 | 127.1 s, 124.5 to 128.7 | median IoU 0.946, 10th percentile 0.854 |
| MLX with float16 weights and memory | 96.7 s, 94.4 to 104.5 | median IoU 0.946, 10th percentile 0.854 |

Nothing beats bfloat16. Float16 and the faster MLX variant land inside its range of times, and float32 takes twice as long. MLX also moves his edge about as far as SAM 2.1 tiny does. Part of that comes from the port resizing frames with a different filter, not from the arithmetic. No license was found for the MLX port's code. Tracking stays on PyTorch in bfloat16.

### The SAM slot

Tracking, matting, the detail pass, `preview` and `window` each take the machine's one SAM slot, a flock on `~/.local/state/bagwork/sam.lock`. The step's worker inherits the lock's fd, so a killed build whose worker lives on still holds the slot. `sam-holder.json` beside it records who holds it.

When both groups have work, short checks and longer jobs alternate. Within each group the oldest live ticket goes first. The holder record says which group took the last turn. Only a build's tracking step gives the slot up early, as [Pausing a build](#pausing-a-build) describes. A new arrival can change the projected wait count.

A `preview` qualifies for a short turn with at most 32 prompts across all objects. A `window` qualifies when the inclusive frame span times the number of distinct objects is at most 32. A step between listed frames changes what the sheet shows, but SAM still tracks the whole span. Builds, matte and detail passes always take long turns. Each pass queues separately.

A ticket in `sam-queue/` names the arrival number, pid and group. Waiters hold a flock on their own ticket. The kernel drops the flock on exit, so the next waiter can remove a dead ticket even if the machine reuses the pid. The flock on `sam-queue.join` serializes ticket numbering. The next number follows the highest ticket still present. The chosen waiter tries the GPU lock without blocking. Once it holds that lock, it checks the order again before recording its turn. A suspended joiner cannot block tickets already in line. A job suspended inside that lock triggers a wait message every 30 seconds.

While it waits, a step prints its place in line every 30 seconds, such as `waiting for SAM, 2 ahead`. The count leaves the holder out. The waiter at the front also prints who holds the slot and its progress, such as `waiting for SAM, 0 ahead, held by ...`. Waiters further back have not tried the lock, so they make no claim about it.

While any waiter has an older ticket without a group, everyone follows arrival order. Jobs that predate tickets can still take a free slot ahead of the line. Once it holds the slot, it waits until `BAGWORK_MIN_FREE` percent of memory is free.

### Pausing a build

In the daily build logs up to 2026-12-24, 156 of 305 `preview` and `window` runs waited for the slot, about 310 s each on average. A build held it in 9 of 10 of their wait reports. Handing over between prompt groups would only halve that wait, because over half of the builds track one group.

So `track.py` hands over between frames. After each tracked frame of a build it asks whether a short check is in line, once it has held the slot for `MIN_TURN`, 60 seconds. If one is, it saves the group's progress, exits with `PAUSED` and gives the slot back. `clips.py` joins the line again with ticket number 0, which puts the build ahead of every other long job. The turn rule sends the short check first, then the build. Only one SAM process is ever loaded.

The saved progress holds the masks so far, the passes left to run, every prompted frame's output, and the tracked frames within 16 of where a remaining pass starts. SAM 2.1 reads no other past frame: it looks back 6 frames for mask memory and 15 for object pointers. A change to SAM's memory settings changes the distance, since `Turn.pause` takes it from the predictor. The file sits in a temporary folder that ends with the build, beside a hard link to the `clip.mp4` the build started on, because another command can replace the clip during the wait. If another build caches one of the group's objects meanwhile, the rest of the group starts over.

A pause costs a reload of SAM and the frames. It also drops the image features held in memory [across prompt groups](#sharing-frames-across-prompt-groups). The next turn reads them [from disk](#frame-features-on-disk), or encodes them again when that cache is off or full. A worker whose build was killed never pauses, because nothing would resume it. Detail and matte passes don't pause.

### Window

A refine changes its object's cache key, so `build` tracks that object again over the whole clip. `clips.py window` checks a refine first. It tracks the chosen objects over the frames from the first to the last given, and writes `window.png`: the listed frames plus every prompted frame in that span, each with the masks tinted and the prompts drawn. It writes no masks.

**How.** `track.py` tracks a window and a full track through the same function. Each object gets all its prompts, wherever they fall, because SAM 2.1 attends to every prompted frame. As in a full track, frames from the object's first prompt on are tracked forward and earlier frames backward, but each pass starts at the window's edge when the prompt lies outside it. The only difference from a full track is the memory of frames before the window, which the window does not have.

**Measured** on 2026-11-14 on the M4, with a box refine added to the hoop, 3 runs each:

| Clip, window | Full track of the hoop | Window | Window vs full, per-frame IoU |
|---|---|---|---|
| `den-handles`, frames 150 to 180, refine at 160 | 115.1 s (113.9 to 115.3) | 16.2 s (15.9 to 16.7) | median 0.998, min 0.984 |
| `ray-allen-2013-finals-g6-corner-three-replay`, frames 50 to 80, refine at 60 | 55.1 s (51.8 to 55.2) | 14.6 s (14.5 to 14.7) | median 0.986, min 0.961 |

Loading SAM and the clip adds 1.7 to 5.2 s to either. The window costs about 0.5 s a frame, the same rate as a full track, so it saves in proportion to the frames it skips. End to end, `clips.py window` took 17.4 to 20.7 s when the SAM slot was free. Repeated runs gave identical masks, and `masks.npz`, the object caches and `build.json` hashed the same before and after.

### Checking corrections

`review --edit` requires an explicit manifest and one mystery player. It builds the normal review page and serves a copy with controls at a random loopback URL. Only that page and the preview and save actions are available. The server embeds the review media in the page and checks the host and origin on writes. The offline page stays read-only.

The editor maps clicks to the normalized overlay's own dimensions. It adds the trim offset to the playback frame. A click on an existing prompt extends its points or exclusions and keeps its box. When a frame has several prompts for the player, the last one supplies the preview mask and receives the clicks. Any other frame gets a new refine. Each session keeps hard links to the normalized video and mask caches it opened, plus a copy of the build record. A later build can replace the files without switching the footage in the editor. Preview runs the same SAM prompts as `clips.py preview` in a temporary directory. It leaves the built masks and videos alone.

The Ball tab renders the full trimmed silhouette from the same pinned inputs, including the detail or matte layer when present. It needs no SAM slot. Saving a player prompt makes these masks stale, so the editor requires a rebuild before another ball preview. A placement replaces any key on that frame and splits a hide around it. Hiding keeps the underlying keys. Reset removes both keys and hides inside the selection.

Save accepts only the latest successful preview in the session. A new preview invalidates the previous one. Both the editor and `add` lock the manifest directory while they compare the original bytes and replace the file. A change since the initial read cancels the save. The next build uses the usual prompt cache keys.

`preview` compares the mystery player's prompted frames against his last built SAM masks. `window` compares every frame it tracks for him. Pink shows lost pixels and cyan shows additions. Losing at least 5% of the old mask prints `CHECK` and adds that frame to the window sheet even if the requested step skips it. A full rebuild of `masks.npz` reports the same losses across the whole track. Gains elsewhere cannot cancel losses. A window has less tracking history and a correction may intentionally remove pixels, so the warning asks for a look.

`build.json` remembers the player's object index, object cache name, clip recipe and mask recipe. Comparisons read that one object cache and skip stale footage, a changed mystery index or a cache that now belongs to another object. For older builds the ordered mask recipe hash can identify the previous cache when only the mystery player's prompts changed. If it cannot, build once before editing to establish the baseline.

### Review sheets

`clips.py sheets` builds the clip, then `sheets.py` writes labeled stills covering every rendered frame. A frame where the ball has no position, or where he is off screen, is left out of that set. They show the source video, so they stay on this machine.

- `balls-*.jpg` follows the ball. A ring marks the ball's position and size in the review page's colors, with the source of its position in the label. On a `mask` frame the render draws SAM's own shape, which can be less than the ring. A red `HIDDEN` label means the render draws no ball, and the dashed ring is only where the track would put it. `OUT OF CROP`, here and on the body sheets, means the render's crop leaves the ball or him out.
- `body-*.jpg` follows the mystery player. Magenta outlines what is drawn white as him, from the matte or detail layer when the clip has one, plus any motion repair. It leaves out the few pixels a detail render fills between him and the ball. Cyan outlines the other players. Another player's limb inside the magenta is drawn as him.
- `render-*.jpg` is the finished silhouette, small, to see each frame whole.

When the render crops the frame, an orange line on the ball and body sheets marks the crop's edge. The ball, the crop and his outline come from the functions `silhouette.py` renders with. Frames are numbered as the tracker numbers them, and the command fails if either video ends before a frame it needs.

It first prints the spans where a flaw is most likely: no ball drawn, a ball position that was inferred, a ball drawn over another player, and frames where his SAM mask overlaps another player's or grows suddenly, whatever layer draws him. These are hints, not a review. A steady mask that holds a defender's arm for a second trips none of them.

`--frames` limits the sheets and the printed spans to the frames around a fix, and swaps `render-*.jpg` for `pair-*.jpg`, the source beside the silhouette.

### Raw mask dips

`qc.py` looks for a loss of area over one or two frames between two larger masks of the mystery player. Both neighbors must be visible and average over 1,000 pixels. Each affected frame must fall more than 20% below that average. On a single prompted frame, a drop of more than 5% below the average also flags even if one neighbor is smaller. A player moving toward the camera can lose a shoe while his mask grows. The flag reports the largest share lost and uses clip frame numbers, limited to the render.

These are review thresholds. An occlusion can trigger them, and the final shape may already have fixed a dip in the raw masks. A two-frame gap needs a prompt or a different shape. Review the source and the final silhouette before repairing an isolated loss.

### Matting

SAM's masks are 720p and blocky at a player's edge, so hands and the ball handler's shape blur together. A matte of the mystery player alone, made from the full-resolution source, gives his edge. Only he is matted. Matting every player costs a model run each and draws the eye away from him.

**When.** A clip whose `"shape"` resolves to `"matte"`. A machine without MatAnyone 2 prints `matte: off` with the reason and renders SAM's silhouette, so the build still works there.

**`matte.npz`.** It covers the render's frames only, `[first, end)` of `clip.mp4`.

| Key | Shape | Holds |
|---|---|---|
| `alpha` | uint8 `[n, h, w]` | the model's raw alpha on the crop, at model size, before any curve |
| `first` | int | the clip frame of `alpha[0]` |
| `origin` | int `[n, 2]` | each frame's crop corner `(x, y)` in source pixels |
| `crop` | int `[2]` | the crop's `(width, height)` in source pixels. The scale is `alpha`'s size over it. |
| `source` | int `[2]` | the source's `(width, height)` |
| `source_frames` | int `[n]` | the source frame each clip frame was matted from |
| `seeds` | int `[k]` | the clip frames that seeded the model |
| `flashes` | int `[m]` | the clip frames dimmed to their neighbours before the model saw them |
| `height` | float | his median box height in clip pixels, which the gate is a share of |

**How `matte.py` makes it.**

- **Frame map.** A 59.94 fps source does not land on the 30 fps clip by a fixed step. Each clip frame takes the source frame within three of its timestamp whose pixels match it best, on 320×180 gray thumbnails.
- **Crop.** A square that follows his smoothed SAM box, 1.5 times the 95th percentile of his box's longer side, in source pixels. The model sees it at 960 pixels. When the square would not fit the source, the crop is the whole frame.
- **Flashes.** A frame more than 15% brighter than the median of the three frames either side of it is a camera flash. It is scaled to that median before the model sees it.
- **Seeds.** A seed is a frame where his SAM mask, grown by 12 pixels, touches no other player and his area is 80% to 125% of his median. The frames split into equal stretches of about 60, and one seed per stretch keeps a lost matte from running far. Each seed mattes the frames nearer to it than to any other seed, forward and backward.
- **Refine.** At render time, a levels curve `clip((a - 0.12) / 0.5, 0, 1)` stops motion blur ghosting. The result is limited to his SAM mask grown by the gate, which is 4% of `height` and at least 3 pixels, so it can't drift onto a defender. Inside his SAM mask shrunk by the gate it is solid, which fills holes.
- **Fallback.** At render time, a frame whose refined matte overlaps his SAM mask with an IoU under 0.5 falls back to SAM.

The model step runs under the SAM slot with the same `BAGWORK_MIN_FREE` gate, because it shares the GPU. It runs about 0.65 s a frame on an M4 and peaks near 8 GB.

**Cache recipe.** The code `matte.py`'s `main` reaches, which holds the crop and seed settings, the `source.mp4` hash, the mystery player's mask cache key and the other players' keys, because seeds avoid them, the render's frames, the MatAnyone 2 commit and the weights' sha256. Seeds come from those masks by code `main` reaches, so the key covers them.

**How `silhouette.py` reads it.** `clips.py` passes the matte's path in the render spec. With a matte, the mystery player's layer is the refined alpha, sampled from source pixels straight to the output, and every layer renders at 720 tall, or the source's height when that is less. A fallback frame draws his SAM mask. Without a matte, the render is the same as before matting existed, at the crop's own size, and ffmpeg scales it to 720.

**Ball.** With a mystery player, the ball draws in his white, so he and the ball read as one shape, as on guessjumpshot.com. A ball in front of his body disappears into him, which is the cost of one shape. It draws in the same layer order as before, over him. `"ball": "orange"` in the track spec keeps the orange ball. `"ball_edge": <px>` adds a dark edge that many pixels wide at 720 tall where the ball overlaps him, for either colour, and defaults to 0. The tested widths were 3 for orange and 1.5 for white. A clip with no mystery player keeps the orange ball and no edge. The ball's tracking, its shape checks and the rule that hides it on long gaps are unchanged.

Two looks were tried and not built. His matte drawn over the ball claims 60 to 75% of the ball. A ball that is white only while he holds it depends on `holders`, which gave the ball to the wrong player through a whole handles sequence, and the colour crossfade read as skin.

**QC.** `qc.py` adds two clip-wide flags from `matte.npz`. `matte fallback` flags when more than 5% of matted frames fell back to SAM. `matte ghosting` flags when more than 20% of matted frames have the raw matte leaving over 5% of his SAM core under 0.5. Either flag means the matte struggled, and the review should compare it with `"shape": "detail"` and `"shape": "sam"`.

The thresholds come from blind judging on 2026-11-12. Player B's matte that won, `hou-drive`, ghosts on 10% of frames. Three that lost ghost on 26 to 66%: `lac-pnr-dunk`, `den-iso` and `cle-self-lob`. `den-iso` also falls back on 6%. Player A's close clip, where the matte won 14 of 14 frames, ghosts on 2%. The fourth loser, `den-block`, passes both checks. He fills most of its frame, so the crop is the whole source and the matte adds little over SAM, and no measure here sees that. [Judgments](#judgments) scores both thresholds against these verdicts.

**Install.** MatAnyone 2 lives outside the checkout in `~/.local/share/bagwork/matte/`, so every worktree on a machine shares one copy. Its own venv keeps OpenCV, SciPy and a non-commercial package out of the SAM venv. Its `pyproject.toml` fails to build a wheel at the pinned commit, so it installs editable from a checkout.

```sh
M=~/.local/share/bagwork/matte
git clone https://github.com/pq-yang/MatAnyone2.git $M/MatAnyone2
git -C $M/MatAnyone2 checkout 0079197acd6d16a741f71558809c06c586c579e0
python3.14 -m venv $M/venv
$M/venv/bin/pip install --no-deps -r matte-requirements.txt
$M/venv/bin/pip install --no-deps -e $M/MatAnyone2
curl -L -o $M/matanyone2.pth https://github.com/pq-yang/MatAnyone2/releases/download/v1.0.0/matanyone2.pth
```

`--no-deps` holds every version to `matte-requirements.txt`. MatAnyone 2's own list adds its demo's GUI and training packages, which inference never imports. Before each matte, `clips.py` checks the checkout's commit and the weights' sha256 against the pins and turns matting off with the reason when either differs.

**Licence.** MatAnyone 2 is under the S-Lab License 1.0. Its terms, from `LICENSE.txt` at the pinned commit:

> Redistribution and use for non-commercial purpose in source and binary forms, with or without modification, are permitted provided that the following conditions are met: [...] In the event that redistribution and/or use for commercial purpose in source or binary forms, with or without modification is required, please contact the contributor(s) of the work.

Use is non-commercial only. Renders made with it must not be used commercially without the authors' permission. Turning matting off for every clip removes the dependency.

### Detail

SAM tracks everyone on the 1280×720 clip and predicts each mask on a 256-cell grid over the whole frame, so a player 130 pixels tall is about 26 cells tall and his hands, the ball and his legs blur together. The detail pass gives the mystery player his own SAM 2.1 run on a crop that follows him in the full-resolution source. SAM still predicts on a 256-cell grid, but over the crop, so he is about 180 cells tall. The matte does the same job when he is large and clear of others, and ghosts when he is small or crowded, which is when the detail pass gains most. On a close clip it adds little and can speckle, so it is not the default there.

Prototyping on player A's clips settled four things. SAM's video mode over the crop sequence beats image mode per frame, which grabbed the defender more and flickered about 25% more. The zoomed mask must be his shape itself: used only to gate the matte, it changed almost nothing. A 1080 render adds nothing, so the render stays 720 tall. And the 720p track decides who is who, while the zoomed mask decides his edge.

**`detail.npz`.** It covers the render's frames only, `[first, end)` of `clip.mp4`.

| Key | Shape | Holds |
|---|---|---|
| `prob` | uint8 `[n, ch, cw]` | SAM's probability that each crop pixel is him, the sigmoid of its logits times 255, at the crop's source size |
| `first` | int | the clip frame of `prob[0]` |
| `origin` | int `[n, 2]` | each frame's crop corner `(x, y)` in source pixels |
| `crop` | int `[2]` | the crop's `(width, height)` in source pixels |
| `source` | int `[2]` | the source's `(width, height)` |
| `source_frames` | int `[n]` | the source frame each clip frame was cut from |
| `height` | float | his median box height in clip pixels, which every width below is a share of |
| `seeds` | int `[k]` | the clip frames prompted from his mask in `masks.npz` |
| `refines` | int `[m]` | the clip frames prompted by the manifest's detail refines |

`prob` keeps SAM's raw output, before the ownership rule, so that rule, the speckle rule, the fallback and their QC run on it at render time and a change to them never re-runs the model.

**How `detail.py` makes it.**

- **Frame map and crop.** The matte's: the source frame that best matches each clip frame, and a square that follows his smoothed box, 1.5 times the 95th percentile of its longer side, or the whole frame when that doesn't fit. SAM sees each crop at its source size and scales it to 1024 itself.
- **Prompts.** Each seed frame, picked by the matte's seed rule, gets his box from `masks.npz` padded by 4% of his height, one keep point deep inside each third of his mask from top to bottom, and one avoid point deep inside each other player's mask in the crop. Every prompt maps clip pixels to crop pixels through the crop's origin and the source's scale.
- **Model.** SAM 2.1 large, the tracker's model, in video mode over the crop sequence, forward from the first prompted frame and back from it, under the SAM slot with the same `BAGWORK_MIN_FREE` gate. Its state stays on the GPU: offloaded, SAM copies each mask to the CPU without waiting, and the masks propagation yields read as empty. On player A's wide clips, with crops of 432 to 528 pixels, small ran about 0.5 s a frame and the build peaked at 5.6 to 6.9 GB resident. Large's detail passes peaked at 7.0 to 7.6 GB in the model comparison.
- **Fallback.** At render time, a frame where his mask in `masks.npz` is empty, or where his owned mask scaled to the clip overlaps it with an IoU under 0.3, draws his mask from `masks.npz`. The bar is low because the 720p mask is the coarse one. On `den-handles` the two agree at a median IoU of 0.9 and a 10th percentile of 0.8 when the detail pass is right.

**Ownership.** His mask in `masks.npz` decides who is who, and `prob` decides his edge. Per crop pixel, with `p` its probability:

1. Beyond his mask in `masks.npz` grown by 8% of his height, he is absent. That bounds the pass to him, so a defender it grabs past that reach never draws.
2. Where `p` is at least 0.65 or at most 0.35, SAM is sure, and its answer stands, even over another player's mask. He draws on top of the gray players anyway.
3. Where `p` is between, another player's mask, shrunk by a clip pixel, takes the pixel from him, and the pixel is "ceded". Elsewhere `p` stands.
4. Inside his mask in `masks.npz` shrunk by 6% of his height, away from every other player's mask, he is solid. Dark shorts on a dark defender leave SAM unsure inside his body, and this fills them.

The prototype cut his leg on `den-handles` frame 52 and `okc-pullup-close` frame 63 because it removed every pixel another player's 720p mask held, sure or not. Rule 3 cedes only the unsure ones.

**Speckle.** After ownership, a piece of him not joined to the rest smaller than 2% of his area is removed, and a hole in him smaller than 1% of his area is filled. Joined means 8-connected at the crop's resolution. A real limb past a defender is a bigger piece than that, and SAM's specks on a light floor are smaller. To find those pieces, `components` joins horizontal runs in adjacent rows wherever they overlap or touch at a corner. The first pixel of each piece gives its label, so ties keep the same order.

**Ball.** His edge comes from the crop and the ball's from the 720p clip, so they do not meet where he holds it, and a thin dark ring shows between them. At render, where the ball is within 3 pixels of him at 720 tall, the gap between them is closed by a closing of the two together, and the closed pixels draw as him. With the white ball, the two read as one shape.

**Refines.** An agent fixes a wrong spot on the mystery player object with `"detail"`, a list of `{"frame", "points", "avoid", "box"?}` in clip pixels, like a track refine. Each refine's frame is prompted with the seed's automatic prompts for that frame plus its points, and its box in place of the automatic box when given. A refine re-runs only the detail pass. `clips.py crops <id> --frames 40-70:3 --detail` writes `detail.png`: each frame's crop from the source, gridded in clip pixels so a point read off it is a refine as is, with his owned mask outlined, ceded pixels in red, removed speckle in yellow and the refine's points drawn.

**QC.** `qc.py` adds three per-frame flags from `detail.npz`, each a run of frames.

| Check | Flags a frame where | Worst |
|---|---|---|
| `detail disagrees` | his owned mask at clip size overlaps his `masks.npz` mask with an IoU under 0.45 | lowest IoU |
| `detail speckle` | the speckle rule removed or filled more than 3% of his area | largest share |
| `detail ceded` | other players took more than 8% of his area under rule 3 | largest share |

Each points the review at a frame to look at with `crops --detail` and maybe fix with a refine.

**Cache recipe.** The code `detail.py`'s `make` reaches, which holds the prompt settings, the `source.mp4` hash, the mystery player's mask cache key and the other players' keys, because the avoid points come from them, the render's frames, the detail refines, and `TRACK_VERSION`, which a change of SAM model bumps.

**How `silhouette.py` reads it.** `clips.py` passes its path as `"detail"` in the render spec. His layer is the owned alpha, sampled from source pixels to the output like the matte's, at 720 tall. A fallback frame draws his mask from `masks.npz`. The ball's gap is closed as above.

### Judgments

`DETAIL_BELOW`, `GHOST_FRAME`, `MATTE_GHOSTING` and `MATTE_FALLBACK` each rest on a few human verdicts. `judge.py` keeps those verdicts as data and scores the thresholds against them, so a change to a threshold says at once which verdicts it breaks.

**`judgments.json`.** Clip ids name the player, so it lives at `$BAGWORK_CONTENT/judgments.json`, never in the repo. It is `{"clips": {<id>: {"verdict"?, "flags"?}}}`.

| Key | Holds |
|---|---|
| `verdict.winner` | the shape that won: `"matte"`, `"detail"` or `"sam"` |
| `verdict.how` | how the verdict was found, such as `"blind judging, 2026-11-12"` |
| `verdict.rests_on` | the rules it is evidence for: `"auto"`, the shape `"auto"` picks, and `"matte qc"`, the two matte flags |
| `verdict.evidence` | the evidence in words |
| `flags` | `qc.json`'s flags, each with `"real"`: `true`, `false`, or `null` until a review labels it |

A verdict that rests on `"auto"` is right when `"auto"` picks the matte exactly when it won. `"auto"` picks only the matte or the detail pass, so a verdict that SAM won is right under it when it avoids the matte. One that rests on `"matte qc"` is right when neither matte flag fires exactly when it won. `den-block` rests on neither, because no measure sees why its matte lost.

**Run.** `~/.local/share/bagwork/sam/venv/bin/python judge.py <judgments.json> <manifest> [...] [--clips DIR]`. It reads each judged clip's mystery player from the manifests, and his masks and matte from `masks.npz` and `matte.npz`, over the frames the matte covers. It writes nothing. It prints:

- per verdict, his height share, the ghosting and fallback shares, and whether today's thresholds give it
- per threshold, the values that give every verdict with the others at today's values, rounded inward to three decimals so every value shown passes
- per QC check, its flags labelled real, false and unlabelled, and its precision over the labelled ones

It exits 1 when today's thresholds get a verdict wrong.

On 2026-11-14 the backfilled file reproduces every share above to the whole percent and gets no verdict wrong. `DETAIL_BELOW` holds from 0.229 to 0.261, `GHOST_FRAME` from 0.025 to 0.063, and `MATTE_GHOSTING` from 0.097 to 0.262. `MATTE_FALLBACK` can take any value from 0 to 1, because `den-iso`, the one clip that falls back on more than 5%, also ghosts on 66%. No verdict yet needs the fallback check. Player B's four losses are SAM wins, because their approved renders kept SAM's shape. Player A's wide clips are recorded as detail wins from the detail pass's prototyping, not blind judging.

### Rendering from cached masks

`clips.py build` runs `silhouette.py --encode` to stream RGB frames to ffmpeg as uncompressed PPM. Running `silhouette.py` directly without that flag still writes numbered PNGs. A gray clip blends one channel and expands it to RGB just before encoding. A clip with an orange ball blends all three.

The crop and ball checks use the first and last occupied rows for each player's height. Only the ball and hoop need centroids. At native size each mask needs blurring and blending only inside its box plus padding for the blur. The gap and edge rules still get full coverage maps for the ball and mystery player.

By default a replacement ball uses the clip's median accepted radius. With `ball_adaptive`, the renderer excludes keyed and hidden frames and estimates radii from the area of unclipped masks with aspect ratio at most 1.5. It takes a median within two frames of each sample and interpolates between samples. With fewer than two samples it uses a constant radius, falling back to 6% of player height when no accepted masks remain. Accepted ball masks keep their own shape.

The crop uses the ball track before visibility rules clear any pixels. A `ball_hidden` range suppresses even an observed ball. `ball_occlusion` only suppresses inferred positions in gaps of up to three frames, when player masks cover at least 80% of the visible disc. Overlap cannot tell which object is in front. A key can put the ball back on a frame the rule gets wrong.

On 2026-12-14 the M4 rebuilt the public replay (198 frames, 11 objects, full frame, SAM masks) with a different `ball_keys` correction on each run. After one warmup, three paired runs alternated which version ran first. Median wall time for `clips.py build` fell from 24.95 s to 2.49 s, including the contact sheet and verification. Each pair had identical MP4, contact sheet and QC bytes. These times exclude tracking and any wait for the SAM slot. A prompt change still needs tracking, and a clip with a detail or matte pass still computes the mystery player's layer.

Two clips with cached detail passes timed just the render and encode, one run per version on each clip. A 189-frame full view fell from 86.7 s to 19.0 s and a 184-frame crop following the ball handler from 28.2 s to 11.5 s. Both pairs produced identical MP4 bytes.

`dilate` grows a mask by a disk whose radius is a share of the player's height. It builds the disk from horizontal runs, so its cost rises with the radius and not with the disk's area. On 2026-12-24 the M4 ran each whole step on two clips with cached detail passes, three alternating pairs per step. For a player 485 pixels tall, median wall time fell from 17.5 s to 2.9 s for `qc.py` and from 19.8 s to 4.3 s for the render and encode. For one 175 pixels tall it fell from 2.7 s to 1.8 s and from 9.1 s to 7.7 s. Output bytes were identical.

### Motion repair

`track.motion_repairs` lists individual clip frames to fill at render time. Each must be in the render, with the mystery player visible in both adjacent clip frames. A duplicate or adjacent repair would reuse a suspect neighbor, so the build refuses it. The list defaults to empty.

`motion.py` reads the two neighboring RGB frames from `clip.mp4` and crops to the union of the player's boxes with 48 pixels of padding. OpenCV's DIS optical flow estimates motion in both directions. Warping each mask's signed distance to its edge halfway along that motion and averaging the two gives an estimate of the missing shape. A camera flash on the broken frame itself cannot affect the flow.

The masks come from the selected SAM, matte or detail layer at clip size. Outside a trim, or when a layer falls back, the tracked SAM mask supplies the shape. Only missing pixels unclaimed by another player are eligible. The render adds them to the player's layer in the original crop. Ball tracking, camera planning, the overlay of raw masks and QC keep their original inputs. Changing the list rebuilds the silhouette and contact sheet from the cache. The repair code, frame reader, OpenCV pin and clip recipe are inputs to a repaired render only.

On the public replay, frames 77, 84 and 192 lost a raised arm and shoes during a flash, part of a shoe and part of a lower leg. All three triggered the raw check. Repairing those frames added 14,513, 2,479 and 1,888 mask pixels. Motion estimates can overextend a limb in fast action. Check the result against its neighbors and remove a repair that makes it worse.

### Encoding

`silhouette.mp4` uses the shared `ENCODE` in `clips.py`: libx264, preset medium, CRF 20, yuv420p and a keyframe every 15 frames. A test on 2026-11-14 tried to use the unused byte budget for sharper edges. It did not change the encode. Every library render would fit the limit at CRF 16, but a 20-second render, the longest a clip is planned to run, has no budget to spare.

**Method.** Eight library clips, 118 to 450 frames, wide and close, were each drawn once by `silhouette.py`. Each set of lossless PNG frames was then encoded with 20 settings: CRF 22 to 14 with preset medium or slow, each with and without `-tune animation`. Each encode was compared with its PNGs in RGB by PSNR, by SSIM and by PSNR on a 3-pixel band around the edges. x264 is deterministic, so a second encode gave the same bytes, and the only spread is between clips.

**Results.** All gains are edge-band PSNR against today, as the median over the eight clips.

| Setting | Bytes | Edge PSNR |
|---|---|---|
| CRF 18 | +16% | +1.7 dB |
| CRF 16 | +35% | +3.3 dB |
| `-tune animation`, CRF 20 | +10% | +1.4 dB |
| preset slow, CRF 20 | 0% | +0.2 dB |
| slow and `-tune animation`, CRF 18 | +27% | +3.2 dB |

- The codec limits the edges, not the chroma. Today the edges measure 31.0 to 33.2 dB. The same frames through yuv420p with no codec measure 44.1 to 44.8 dB. Every library clip has a mystery player, so the ball draws white and the renders are gray. 4:2:0 costs them nothing.
- Close clips are the densest. `okc-pullup-close` takes 109 KB a second at today's settings, so a 20-second close render would be about 2.18 MB, over the 2,000,000-byte limit. No setting that sharpens the edges keeps a 20-second render of every clip under 1.6 MB. CRF 22, which blurs them, still reaches 1.87 MB.
- `-tune animation` matches today's edges at CRF 22 with 6% fewer bytes. It uses more reference frames, which raises the H.264 level from 3.1 to 4.0, or to 5.0 with preset slow.

A sharper encode needs a per-render byte budget first, such as a CRF chosen from the clip's length, or a byte check in `build`.

### Temporal smoothing

Without an explicit motion repair, `silhouette.py` draws each layer from that frame's mask or pass alone, so SAM's frame-to-frame jitter at an edge shows. Smoothing each layer's coverage over time at render was tried on 2026-11-14 and not built. No variant removed enough jitter to be worth the tears it puts in fast-moving limbs.

**Measure.** Each layer's coverage is taken over the frames the viewer sees, each frame in its own crop window. Wobble is the coverage that moves out and comes back within 6 frames (0.2 s): the sum of the frame-to-frame changes over the window, less the net change across it, per pixel of edge. A one-frame and a two-frame wobble count the same. A part that crosses a pixel and leaves it within 0.2 s counts too, so a thin limb in steady motion scores as wobble, and a filter that deletes it scores as removing wobble. So each share removed below is a drop in this wobble measure, not a share of the jitter. On synthetic discs, a disc in steady motion scores 0.05 px a frame, and 1 px of jitter in its radius raises that to 0.18. Each variant was also checked for the area it adds or cuts more than 2 px from that frame's own shape, and for how much it softens the edge. A first count of one-frame reversals alone was dropped, because a 3-frame median removes most of them by design: 0.57 to 0.05 px on a 12-frame stretch of `den-handles`.

**Clips.** Eight library clips, re-rendered from their cached `masks.npz`, `matte.npz` and `detail.npz` with no model run: player B's `hou-drive` (matte), player A's `den-handles`, `gsw-drive` and `tor-drive` (detail) and `okc-pullup-close` (matte), and player C's `phi-go-ahead-three` (detail), `atl-courtside-handles` (matte) and `mil-slomo-dunk` (SAM). Seven re-render pixel for pixel like the library's `silhouette.mp4`. The library's `mil-slomo-dunk` render differs from what its manifest, which now sets `"shape": "sam"`, renders today, so that clip measures today's render.

**Today.** The mystery player's edge wobbles 1.7 to 2.9 px a frame, and the gray players' 1.2 to 3.5. Part of that is the crop window and the broadcast camera moving, which no per-layer filter removes. On the holder clips, the hoop's mask barely changes, and every variant leaves at least 90% of its 0.6 to 2.2 px.

| Variant | His wobble removed | Worst area added or cut on one frame | Seen on fast frames |
|---|---|---|---|
| 3-frame average | | | widens his soft edge about 8 times, 1.5 to 11.7 px over `den-handles` |
| 3-frame median | 14 to 50% | 1,000 to 6,900 px² | cuts an arm off on `mil-slomo-dunk` frame 254, shreds his legs into slivers on `tor-drive` frame 56 |
| median kept within 2 px of today | 5 to 19% | none past 2 px | |
| median kept within 4 px of today | 10 to 31% | 290 to 930 px² | streaks along his legs on `tor-drive` frame 56 and a notched arm on `mil-slomo-dunk` frame 254 |

A median of three soft edges that don't line up makes a jagged edge wherever a limb moves more than a few pixels a frame. Bounding it to today's shape only shrinks the band where that happens. On fast frames the plain median cuts 1.3 to 6.3 px off the ball's edge, so the ball would stay unsmoothed whatever won. A 3-frame average aligned on each layer's centroid and an average used only while the layer barely moves were tried on `den-handles` under the first count. The aligned one widened his edge to 7.5 px, against the plain average's 11.7, and the gated one removed none of his wobble.

The 2 px bound keeps 29 to 54% of the plain median's gain. The measure can't say how much of the rest is jitter and how much is fast limbs the median deleted. One-frame pieces such as his legs merging on `den-handles` frame 67 are one source a fix where the masks are made, in SAM's prompts or the detail pass's speckle rule, could target.


## Tooling

`pyproject.toml` holds the ruff and ty config. Line length is 120. Rule sets are `E`, `F`, `I`, `B`, `UP`, `SIM`, `ERA`, `ARG`, `BLE`, `C4`, `C90`, `PIE`, `RET`, `RUF`, `PTH`, `PL`, `FURB` and `PERF`, less `PLR2004` (magic values), `PLR0913` and `PLR0917` (argument counts). `max-complexity` is 14, so a check table or a state machine can stay one function. `subprocess.run` always names `check`. `ruff format` owns layout.

| Tool | Version | Used for |
|---|---|---|
| `ruff` (brew) | 0.17.4 | lint and format |
| `ty` (brew) | 0.0.100 | type check |
| numpy, Pillow (SAM venv) | 2.5.4, 13.0.0 | every script |
| opencv-python-headless (optional in SAM venv) | 5.0.0.93 | motion repair only |
| torch, torchvision, SAM 2.1 (SAM venv, see [README.md](../README.md#install-sam)) | 2.15.0, 0.29.2, commit `2b90b9f`, all in `sam-requirements.txt` | `track.py`, `detail.py`, `propose.py` |
| MatAnyone 2 (own venv, see [Matting](#matting)) | commit `0079197`, weights sha256 `5e9821e4…5914` | the mystery player's matte. S-Lab License 1.0, non-commercial use only. |

`python.yml` runs on pull requests, on pushes to `main` and on manual dispatch. It runs `ruff check`, `ruff format --check`, `ty check` and `python3 -m unittest discover tests`, and sets `timeout-minutes: 5`. `ty check` runs against numpy, Pillow and huggingface_hub at the versions `sam-requirements.txt` pins. torch, torchvision, SAM and MatAnyone 2 are too big to install there, so `pyproject.toml` lets their imports go unresolved and they type as `Any`.
