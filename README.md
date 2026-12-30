<div align="center">

# pylibjxl

**Fast Python bindings for JPEG XL (libjxl) and JPEG (libjpeg-turbo)**

[![CI](https://github.com/twn39/pylibjxl/actions/workflows/build.yml/badge.svg)](https://github.com/twn39/pylibjxl/actions/workflows/build.yml)
[![PyPI version](https://img.shields.io/pypi/v/pylibjxl.svg)](https://pypi.org/project/pylibjxl/)
[![Python versions](https://img.shields.io/pypi/pyversions/pylibjxl.svg)](https://pypi.org/project/pylibjxl/)
[![License: BSD 3-Clause](https://img.shields.io/badge/License-BSD%203--Clause-blue.svg)](https://opensource.org/licenses/BSD-3-Clause)

---

`pylibjxl` provides efficient, high-performance Python bindings for [libjxl](https://github.com/libjxl/libjxl) and [libjpeg-turbo](https://github.com/libjpeg-turbo/libjpeg-turbo). Built with [nanobind](https://github.com/wjakob/nanobind), it features **GIL-free** encoding/decoding and **native async** support for maximum throughput.

</div>

## ✨ Key Features

- 🚀 **High Performance** — C++ core releases the GIL during heavy computation for true multi-core scaling.
- 🔍 **Ultra-Fast Probing** — Extract JXL metadata (width, height, channels, bits) in **< 0.05ms** (~20μs) without decoding pixel buffers.
- 🖼️ **Seamless Pillow Plugin** — Transparent `register_pillow()` with true lazy loading (`probe`), full EXIF/ICC preservation, and fast saving.
- 🐍 **Broad Python Compatibility** — First-class support for Python 3.11, 3.12, 3.13, and **Python 3.14**.
- 📦 **Metadata Excellence** — Full support for EXIF, XMP, and JUMBF metadata, plus ICC color profile management.
- ⚡ **Async-First & Backpressure** — Native `asyncio` integration with double-layer semaphore backpressure for web services.
- 🎯 **Elastic RunnerPool & Memory Pooling** — Dynamic pool scaling, idle runner reaping, watermark buffer pooling, and timeout protection (`CodecTimeoutError`).
- 🖼️ **NumPy Native & Zero-Copy** — In-place decode (`out=array`) and Buffer Protocol support for zero memory allocation.
- 🔄 **Lossless JPEG Transcoding** — Bit-perfect JPEG ↔ JXL roundtrips without pixel decoding.

---

## 🛠️ Installation

### Install from PyPI
```bash
# Recommended: Using uv
uv pip install pylibjxl

# Or via standard pip
pip install pylibjxl
```

### Install from Source
```bash
uv pip install git+https://github.com/twn39/pylibjxl.git --recursive
```

---

## Quick Start

### 🖼️ Basic In-Memory Operations
```python
import numpy as np
import pylibjxl

# Create a test image (Height, Width, Channels)
image = np.random.randint(0, 256, (512, 512, 3), dtype=np.uint8)

# Encode to JXL bytes
data = pylibjxl.encode(image, effort=7, distance=1.0)

# Decode back to NumPy array
decoded = pylibjxl.decode(data)
```

### 💾 File I/O & Metadata
`pylibjxl` handles EXIF and XMP metadata seamlessly.
```python
# Write an image with EXIF metadata
exif_data = b"Raw EXIF bytes..."
pylibjxl.write("output.jxl", image, effort=9, exif=exif_data)

# Read image and its metadata
img, meta = pylibjxl.read("output.jxl", metadata=True)
print(f"Loaded image shape: {img.shape}")
print(f"EXIF size: {len(meta.get('exif', b''))} bytes")
```

### 🔄 Lossless JPEG Transcoding
Reduce JPEG file size by ~20% without losing a single bit of information. The resulting `.jxl` can be restored to the exact original `.jpg`.
```python
# Convert JPEG to JXL losslessly
pylibjxl.convert_jpeg_to_jxl("input.jpg", "input.jxl")

# Restore the bit-identical original JPEG
pylibjxl.convert_jxl_to_jpeg("input.jxl", "restored.jpg")
```

### 🔍 Ultra-Fast Header Probing (`probe`)
Extract JXL dimensions, channels, bit depth, and suggested threads in **< 0.05ms** (~20μs) without decoding pixel buffers or competing for worker threads in the runner pool:
```python
# Probe raw bytes or memoryview
info = pylibjxl.probe(jxl_bytes)
print(info["width"], info["height"], info["channels"])

# Probe file directly (with optional zero-copy mmap)
info = pylibjxl.probe_file("image.jxl", use_mmap=True)

# Async variant for event loops
info = await pylibjxl.probe_async(jxl_bytes)
```

### 🖼️ Seamless Pillow Integration (`register_pillow`)
Seamlessly register `pylibjxl` as Pillow's official JXL codec engine. Enables standard `Image.open()` and `im.save()` with true **lazy loading** (via `probe`), full EXIF/ICC metadata preservation, and multi-core acceleration:
```python
import pylibjxl
from PIL import Image

# Register transparently (idempotent, overrides legacy plugins by default)
pylibjxl.register_pillow()

# Open JXL image (dimensions read in ~20μs via probe, full decode deferred)
im = Image.open("photo.jxl")
print(im.size, im.mode, im.info.get("exif"), im.info.get("icc_profile"))

# Save as JXL with custom effort / quality / lossless parameters
im.save("output.jxl", effort=7, quality=90, lossless=False)
```

### ⚡ Async Support
High-performance non-blocking I/O for web servers and data pipelines.
```python
import asyncio


async def main():
    # Async encoding
    data = await pylibjxl.encode_async(image, distance=0.0)

    # Async file reading
    img = await pylibjxl.read_async("input.jxl")


asyncio.run(main())
```

### 🏗️ Batch Processing (Context Manager)
Using the `JXL` context manager maintains a persistent thread pool, providing a significant speedup for batch operations.
```python
# High-performance batch conversion
with pylibjxl.JXL(effort=7) as jxl:
    for i in range(100):
        img = jxl.read(f"input_{i}.jxl")
        # Process and save as high-quality JPEG
        jxl.write_jpeg(f"output_{i}.jpg", img, quality=95)
```

### 🚀 High-Concurrency Web Servers (FastAPI Example)
`pylibjxl` is engineered for high-concurrency production web servers and microservices. By combining **double-layer backpressure** with an **elastic RunnerPool**, it protects servers from memory exhaustion and CPU thrashing under traffic spikes.

```python
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, UploadFile, status
import pylibjxl

# Allocate an isolated codec with a pool of up to 8 runners and a 3.0s timeout
codec = pylibjxl.AsyncJXL(pool_size=8, timeout=3.0)


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with codec:
        yield


app = FastAPI(title="Image Service", lifespan=lifespan)


@app.post("/encode")
async def encode_image(file: UploadFile):
    content = await file.read()
    try:
        # Step 1: Decode JPEG (GIL released)
        image = await codec.decode_jpeg_async(content)

        # Step 2: Encode to JXL with per-operation timeout (e.g., 2.0s)
        # If all 8 runners are busy and cannot be acquired within 2.0s,
        # it raises CodecTimeoutError rather than queueing infinitely.
        jxl_bytes = await codec.encode_async(image, effort=5, timeout=2.0)
        return jxl_bytes

    except pylibjxl.CodecTimeoutError:
        # Gracefully handle server saturation
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Image encoder is at maximum capacity; please retry shortly.",
        )
```

---

## 🧠 Concurrency & Resource Management (Deep Dive)

### 1. The Concurrency Challenge in libjxl
In the official Google `libjxl` architecture, `JxlResizableParallelRunner` is **stateful and not thread-safe**. A single runner instance cannot be shared across multiple threads or concurrent requests simultaneously.

### 2. The Throughput Formula: $M \times N \le \text{Cores}$
To maximize hardware utilization without causing CPU cache thrashing or context-switch storms, `pylibjxl` organizes concurrency according to the rule:

$$\text{Active Runners } (M) \times \text{Threads Per Runner } (N) \le \text{Available CPU Cores}$$

`pylibjxl` provides optimal presets for different workloads (on Apple Silicon, core counts automatically target **P-cores** to avoid E-core stragglers):

| Workload Mode | Configuration | Characteristics | Best For |
|:---|:---|:---|:---|
| **Auto-Balanced** *(Default)* | `pool_size = 0`, `threads = 0` | Automatically balances $M$ and $N$ (`threads = min(cores, clamp(cores // 2, 2, 4))`) for both fast single-image latency and multi-request scaling. | General applications, mixed web & batch workloads |
| **High-Concurrency Web Server** | `pool_size = Cores`, `threads = 1` | Maximizes global QPS under heavy fan-out; requests execute in parallel without CPU starvation. | High-QPS FastAPI, Django, Celery services |
| **Low-Latency Single Image** | `pool_size = 1`, `threads = 0` (or `Cores`) | Dedicates all effective cores to a single image for minimum latency. | CLI tools, offline pipelines, real-time thumbnails |

### 3. Elastic RunnerPool Lifecycle
- **Zero Cold-Start Latency**: Pre-allocates 1 warm runner upon creation so the first request incurs zero setup overhead.
- **On-Demand Dynamic Expansion**: Spawns additional runners only when concurrent load demands it, up to `max_pool_size`.
- **Thumbnail Fast Path**: Single-group small images (`suggested_threads <= 1`) bypass the parallel runner completely to eliminate thread dispatch overhead.
- **Idle Reaping**: Tracks timestamp activity and automatically deallocates idle runners beyond the baseline after `idle_timeout` (default 30s), reclaiming system memory during traffic lulls.

### 4. Double-Layer Backpressure & Scoped Executor Isolation
In Python web frameworks, shared `asyncio.to_thread` queues are unbounded by default. Under a traffic surge, thousands of coroutines can flood the default thread pool queue, causing out-of-memory crashes or starving unrelated I/O.

`AsyncJXL` solves this with **Scoped Isolation & Double-Layer Backpressure**:
1. **Event Loop Layer (`asyncio.Semaphore` + Dedicated `ThreadPoolExecutor`)**: Runs JXL tasks on a scoped executor (`max_workers = pool_size`) bounded by a semaphore released inside each worker's `finally` hook via `loop.call_soon_threadsafe` (preventing cancellation over-subscription). Excess tasks wait on the event loop with bounded `asyncio.wait_for` timeouts.
2. **C++ Native Layer (`std::condition_variable`)**: Bounded `acquire(timeout)` ensures OS threads never block indefinitely, and closing the pool wakes blocked acquirers immediately.
3. **JPEG Head-of-Line Isolation**: Fast async TurboJPEG operations bypass the JXL semaphore so quick JPEG requests are never blocked behind slow JXL encodes.

```python
# Check real-time pool metrics
print(f"Total runners: {codec.total_runners}")
print(f"Available runners: {codec.available_runners}")
print(f"In-use runners: {codec.in_use_runners}")
```

### 5. Timeout Protection & `CodecTimeoutError`
Both sync and async operations accept a `timeout` argument in seconds. When the runner pool cannot satisfy an acquisition request within the specified time, it raises `pylibjxl.CodecTimeoutError`.

`CodecTimeoutError` inherits from Python's standard `TimeoutError`, allowing catch-all handling:
```python
try:
    data = await codec.encode_async(image, timeout=1.0)
except pylibjxl.CodecTimeoutError:
    # Specific codec timeout
    pass
except TimeoutError:
    # Standard Python timeout handler catches it too
    pass
```

---

## 📈 Performance & Stability

`pylibjxl` is engineered for high-throughput production environments.

### 🚀 pylibjxl vs. pillow-jxl-plugin Comparison

*Tested with `pytest-benchmark` on Apple Silicon (10-core, 8P+2E), 1440×960 RGB image (Median latency, default settings):*

| Test Scenario | pillow-jxl-plugin | pylibjxl (Default Auto-Balanced) | Comparison Result |
|:---|:---:|:---:|:---|
| **JXL Decode Latency** | 15.69 ms | **13.97 ms** | **pylibjxl is ~11% faster out of the box** |
| **JXL Encode (effort=1)** | 18.13 ms | **17.44 ms** | **pylibjxl is ~4% faster** |
| **JXL Encode (effort=4)** | 33.59 ms | **32.75 ms** | **pylibjxl is ~3% faster** |
| **JXL Encode (effort=7)** | 170.86 ms | **166.82 ms** | **pylibjxl is ~2% faster** |

> [!TIP]
> **Need even lower single-image latency?**  
> `pylibjxl` defaults to P-core auto-balancing so both single-image latency and concurrent requests stay fast without thread contention. For dedicated single-image CLI scripts that can monopolize all P-cores, use `pylibjxl.JXL(pool_size=1)` (~10.6 ms decode on the same benchmark).

### 📊 Multi-Core Concurrency Throughput Scaling
*Evaluated with `pytest-benchmark` on Apple Silicon (1440×960 RGB image, concurrent decode):*

| Concurrent Tasks | Total Latency (Median) | Effective Throughput | Speedup vs. 1 Task |
|:---:|:---:|:---:|:---:|
| **1 Task** | 15.93 ms | 62.8 tasks/sec | 1.00x |
| **2 Tasks** | 19.37 ms | 103.3 tasks/sec | **1.64x** |
| **4 Tasks** | 37.46 ms | 106.8 tasks/sec | **1.70x** |
| **8 Tasks** | 72.48 ms | **110.4 tasks/sec** | **1.76x** |

### 🛠️ Key Architectural Advantages
- **GIL-Free Execution**: The C++ core releases Python's Global Interpreter Lock (GIL) during all heavy encoding and decoding tasks.
- **Zero Memory Leaks**: Verified over 500+ consecutive rounds with stable memory footprint.
- **Zero-Copy Buffer Protocol**: `decode(data, out=ndarray)` writes directly into pre-allocated NumPy memory with zero intermediate allocations.
- **Event-Loop Purity**: Array contiguity conversions (`np.ascontiguousarray`) execute inside worker threads to ensure **0ms blocking** on the main asyncio event loop.

---

## 📂 API Reference

### 🖼️ JXL In-Memory Operations

#### `encode(input, effort=7, distance=1.0, lossless=False, decoding_speed=0, *, exif=None, xmp=None, jumbf=None, icc=None, timeout=None) -> bytes`
#### `async encode_async(...) -> bytes`
Encodes a NumPy array into JPEG XL format.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `input` | `ndarray` | *required* | uint8 array of shape `(H, W)`, `(H, W, 1)`, `(H, W, 3)`, or `(H, W, 4)` (supports read-only arrays zero-copy). |
| `effort` | `int` | `7` | Speed/size tradeoff `[1-11]`. 1=fastest, 11=best compression. |
| `distance` | `float` | `1.0` | Perceptual quality `[0.0-25.0]`. 0.0=lossless, 1.0=visually lossless. |
| `lossless` | `bool` | `False` | If `True`, enables mathematical lossless mode. |
| `decoding_speed` | `int` | `0` | Decoding speed tier `[0-4]`. 0=default, 4=fastest decoding. |
| `exif` | `bytes \| Buffer` | `None` | Optional raw EXIF metadata. |
| `xmp` | `bytes \| Buffer` | `None` | Optional raw XMP (XML) metadata. |
| `jumbf` | `bytes \| Buffer` | `None` | Optional raw JUMBF metadata. |
| `icc` | `bytes \| Buffer` | `None` | Optional ICC color profile bytes (defaults to sRGB). |
| `timeout` | `float \| None` | `None` | Optional runner acquisition timeout in seconds. |

```python
# Synchronous encoding
data = pylibjxl.encode(image, effort=9, lossless=True)

# Asynchronous encoding
data = await pylibjxl.encode_async(image, distance=0.5)
```

---

#### `decode(data, metadata=False, out=None, timeout=None) -> ndarray | tuple[ndarray, dict]`
#### `async decode_async(...) -> ndarray | tuple[ndarray, dict]`
Decodes JPEG XL bytes (or any buffer-protocol object) back into a NumPy array.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `data` | `bytes \| Buffer` | *required* | JPEG XL encoded bytes, `memoryview`, `bytearray`, `mmap`, etc. |
| `metadata` | `bool` | `False` | If `True`, returns `(image, meta)` including EXIF/XMP/JUMBF and `"icc"`/`"icc_profile"`. |
| `out` | `ndarray \| None` | `None` | Optional pre-allocated C-contiguous uint8 `ndarray` for zero-allocation in-place decode. |
| `timeout` | `float \| None` | `None` | Optional runner acquisition timeout in seconds. |

```python
# Basic decode
img = pylibjxl.decode(jxl_bytes)

# Decode with metadata
img, meta = await pylibjxl.decode_async(jxl_bytes, metadata=True)
print(f"EXIF size: {len(meta.get('exif', b''))} bytes")
```

---

### 💾 JXL File I/O

#### `read(path, *, metadata=False, out=None, use_mmap=False, timeout=None)` / `async read_async(...)`
Reads a `.jxl` file from disk and decodes it.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `path` | `str \| Path` | *required* | Path to the source `.jxl` file. |
| `metadata` | `bool` | `False` | Whether to return metadata alongside the image. |
| `out` | `ndarray \| None` | `None` | Optional pre-allocated C-contiguous uint8 `ndarray` for in-place decode. |
| `use_mmap` | `bool` | `False` | Use zero-copy OS memory mapping (`mmap`) for file reads. |
| `timeout` | `float \| None` | `None` | Optional runner acquisition timeout in seconds. |

```python
img = pylibjxl.read("input.jxl")
img, meta = await pylibjxl.read_async("input.jxl", metadata=True, use_mmap=True)
```

---

#### `write(path, image, ...)` / `async write_async(...)`
Encodes a NumPy array and writes it directly to a `.jxl` file.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `path` | `str \| Path` | *required* | Destination file path. |
| `image` | `ndarray` | *required* | The image data to encode. |
| `...` | | | Supports all parameters from `encode()`. |

```python
pylibjxl.write("output.jxl", image, effort=7, distance=1.0)
await pylibjxl.write_async("output.jxl", image, lossless=True)
```

---

### 🔍 Ultra-Fast Image Probing

#### `probe(data) -> dict` / `async probe_async(...) -> dict`
Extracts image dimensions, channels, bit depth, animation flag, and suggested threads in **< 0.05ms** (~20μs) without decoding pixel buffers or allocating runner threads.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `data` | `bytes \| Buffer` | *required* | JPEG XL encoded bytes or any buffer object. |

Returns a dictionary:
```python
{
    "width": 1920,
    "height": 1080,
    "channels": 3,
    "has_alpha": False,
    "bits_per_sample": 8,
    "have_animation": False,
    "suggested_threads": 2,
}
```

---

#### `probe_file(path, *, use_mmap=False) -> dict` / `async probe_file_async(...) -> dict`
Probes image metadata directly from a file path.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `path` | `str \| Path` | *required* | Path to the source `.jxl` file. |
| `use_mmap` | `bool` | `False` | Use zero-copy memory mapping for probe header reads. |

```python
info = pylibjxl.probe_file("photo.jxl", use_mmap=True)
print(f"{info['width']}x{info['height']}, {info['channels']} channels")
```

---

### 📷 JPEG Support (libjpeg-turbo)

#### `encode_jpeg(input, quality=95) -> bytes` / `async encode_jpeg_async(...)`
Encodes a NumPy array to JPEG bytes using high-speed libjpeg-turbo.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `input` | `ndarray` | *required* | uint8 array of shape `(H, W)`, `(H, W, 1)`, `(H, W, 3)`, or `(H, W, 4)`. |
| `quality` | `int` | `95` | JPEG quality factor `[1-100]`. |

```python
jpeg_bytes = pylibjxl.encode_jpeg(image, quality=90)
```

---

#### `decode_jpeg(data, out=None) -> ndarray` / `async decode_jpeg_async(...)`
Decodes JPEG bytes (or any buffer-protocol object) to a NumPy array.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `data` | `bytes \| Buffer` | *required* | JPEG encoded bytes or buffer object. |
| `out` | `ndarray \| None` | `None` | Optional pre-allocated C-contiguous uint8 `ndarray` for in-place decode. |

```python
image = pylibjxl.decode_jpeg(jpeg_bytes)
```

---

#### `read_jpeg(path, *, out=None, use_mmap=False)` / `write_jpeg(path, image, quality=95)`
Stand-alone JPEG file I/O operations using libjpeg-turbo (with `read_jpeg_async` / `write_jpeg_async` async variants).

```python
img = pylibjxl.read_jpeg("photo.jpg", use_mmap=True)
pylibjxl.write_jpeg("output.jpg", img, quality=85)
```

---

### 🔄 Lossless Transcoding (JPEG ↔ JXL)

#### `jpeg_to_jxl(data, effort=7) -> bytes` / `async jpeg_to_jxl_async(...)`
Transcodes raw JPEG bytes into a JPEG XL container losslessly.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `data` | `bytes` | *required* | Original JPEG bytes. |
| `effort` | `int` | `7` | Transcoding effort `[1-11]`. |

```python
jxl_data = pylibjxl.jpeg_to_jxl(jpeg_bytes)
```

---

#### `jxl_to_jpeg(data) -> bytes` / `async jxl_to_jpeg_async(...)`
Restores the original JPEG bytes from a transcoded JXL file.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `data` | `bytes` | *required* | Transcoded JPEG XL bytes. |

```python
original_jpeg = pylibjxl.jxl_to_jpeg(jxl_data)
```

---

#### `convert_jpeg_to_jxl(in_path, out_path)` / `convert_jxl_to_jpeg(...)`
File-to-file versions of the above transcoding operations.

```python
pylibjxl.convert_jpeg_to_jxl("input.jpg", "output.jxl")
pylibjxl.convert_jxl_to_jpeg("output.jxl", "restored.jpg")
```

---

### 🏗️ Context Managers

#### `JXL(effort=7, distance=1.0, lossless=False, decoding_speed=0, threads=0, pool_size=0, timeout=None, idle_timeout=30.0)`
#### `AsyncJXL(...)`
Synchronous and Asynchronous context managers maintaining a private, elastic `RunnerPool` with double-layer backpressure and idle reaping.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `effort` | `int` | `7` | Default encoding effort `[1-11]`. |
| `distance` | `float` | `1.0` | Default perceptual distance `[0.0-25.0]`. |
| `lossless` | `bool` | `False` | Default lossless mode. |
| `decoding_speed` | `int` | `0` | Default decoding speed tier `[0-4]`. |
| `threads` | `int` | `0` | Threads per runner (0 = auto-detect). |
| `pool_size` | `int` | `0` | Maximum concurrent runners in the pool (0 = auto-balanced so $M \times N \le \text{Cores}$). |
| `timeout` | `float | None` | `None` | Default acquisition timeout in seconds (`None` = wait indefinitely). |
| `idle_timeout` | `float` | `30.0` | Inactivity duration in seconds before idle runners beyond baseline are reaped. |

#### Read-Only Telemetry Properties
Both `JXL` and `AsyncJXL` expose real-time metrics for health checks and observability:
- `codec.pool_size` (`int`): Maximum allowed runner instances.
- `codec.total_runners` (`int`): Total allocated runner instances currently in memory.
- `codec.available_runners` (`int`): Idle runners ready for immediate acquisition.
- `codec.in_use_runners` (`int`): Runners currently executing encoding/decoding tasks.
- `codec.threads_per_runner` (`int`): Number of internal worker threads per runner.

```python
with pylibjxl.JXL(effort=7, pool_size=4, timeout=5.0) as jxl:
    img = jxl.read("input.jxl")
    jxl.write("output.jxl", img, distance=0.5)
    print(f"Active runners: {jxl.in_use_runners}/{jxl.total_runners}")
```

---

### 🖼️ Pillow Plugin Integration

#### `register_pillow(*, override=True)`
Registers `pylibjxl` as the JPEG XL (`.jxl`) image format plugin for [Pillow](https://python-pillow.org/).

- **True Lazy Loading**: `Image.open()` leverages `probe` to read dimensions instantly (< 0.05ms) without decoding pixel buffers until accessed.
- **Comprehensive Modes**: Supports `RGB`, `RGBA`, `L` (Grayscale), `LA`, and Palette (`P`) modes with automatic conversions.
- **Metadata Roundtrip**: Preserves and restores EXIF (`im.info["exif"]`) and ICC profiles (`im.info["icc_profile"]`).
- **Idempotent**: Safe to call repeatedly; `override=True` replaces any previously registered JXL handlers.

```python
import pylibjxl
from PIL import Image

# Register plugin
pylibjxl.register_pillow()

# Standard Pillow operations
with Image.open("input.jxl") as im:
    print(im.size, im.mode)  # Lazy loaded, <0.05ms
    im_thumb = im.resize((128, 128))
    im_thumb.save("thumb.jxl", effort=7, quality=90)
```

---

### ℹ️ System Information

| Function | Return Type | Description |
|:---|:---|:---|
| `version()` | `dict` | Returns library version (major, minor, patch). |
| `decoder_version()` | `int` | Returns libjxl decoder version integer. |
| `encoder_version()` | `int` | Returns libjxl encoder version integer. |

```python
print(f"pylibjxl version: {pylibjxl.version()}")
```

---

## 📜 License

[BSD 3-Clause License](LICENSE)
