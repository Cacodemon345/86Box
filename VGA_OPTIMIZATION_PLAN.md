# SVGA core optimisation plan (items 1–4)

Scope: the shared SVGA core in `src/video/vid_svga_render.c` and `src/video/vid_svga.c`.
Card-specific renderers (Tseng, "clone", Rage 128, Savage, …) are out of scope, except
where they fall back to the core functions changed here.

| Item | What | Phase |
|---|---|---|
| 1 | Fast path for 8bpp high-res in `svga_render_indexed_gfx`, and removal of the shared statics | B |
| 2 | Copy `svga_t` fields into locals in hot loops | C (renderers), D (write path) |
| 3 | Remove per-pixel indirect calls in 15/16/24/32bpp | C |
| 4 | Latched write path, read mode 1 and XGA hooks | D |

Phase A (tests and benchmark) comes first and gates everything else.

## Ground rules

- **The output stays identical.** Every change in phases B–D must leave the following exactly as they are today: the target buffer (including pixels written past `hdisp`), the final `memaddr`, `firstline_draw`/`lastline_draw`, VRAM, `changedvram`, `fullchange`, the latches and the GDC registers. The tests in phase A enforce this.
- **Quirks are kept, not fixed, in optimisation commits.** If a quirk looks like a bug, it is fixed in its own commit with its own test ("Bugs to fix separately" below).
- **One commit per step**, each with before/after benchmark numbers in the message.
- **The fast paths can be switched off.** A compile-time switch, `SVGA_NO_FAST_PATHS`, turns them off for before/after screenshot comparisons.
- **Only little-endian hosts are supported.** The core already assumes this (`*(uint32_t *) &vram[...]`, where byte 0 is the first pixel). The new word-at-a-time (SWAR) code relies on it too; add a `_Static_assert` or an `#error` on big-endian hosts.
- **Use `restrict` as the codebase already does** (`vid_powervr_pcx_render.c:1131`). This matters because the project builds with `-fno-strict-aliasing` (`cmake/CompilerFlags.cmake:13`).

## Baseline (container, gcc `-O3 -fno-strict-aliasing`, 1024×768, every line redrawn)

| Mode | Current (ms per frame) | Plain loop (ms per frame) |
|---|---|---|
| 8bpp high-res | ~3.0 | ~0.33 |
| 16bpp high-res | ~1.0 | ~0.27 |
| 32bpp high-res | ~0.7 | ~0.27 |

Prototype harness: `/tmp/claude-0/s/470186533022/scratchpad/bench/harness.c`. It links
`vid_svga_render.c` on its own; the only stubs it needs are `edatlookup`, `fontdatksc5601`
and `fontdatksc5601_user`. The scratchpad can be cleared, so phase A turns it into a real
benchmark in the repo.

---

## Phase A: Differential tests and benchmark (no behaviour change)

### A1. Reference copies ("oracle")

- **`tests/video/svga_ref/vid_svga_render_ref.c`:** a verbatim copy of today's `vid_svga_render.c`. It is included from a wrapper that `#define`s every exported `svga_render_*` symbol, plus `svga_recalc_remap_func` and `svga_lookup_lut_ram`, to a `ref_*` name.
- **`tests/video/svga_ref/vid_svga_mem_ref.c`:** verbatim copies of `svga_write_common`, `svga_read_common`, `svga_write_planar`, `svga_chain2_address` and `svga_slow_charge`, renamed to `ref_*`.
  - These copies call the real `svga_decode_addr`, which is not changing.
- **Record the snapshot.** Write the source commit SHA in a header comment.

### A2. `svga_core_tests` (`tests/video/vid_svga_core_test.c`)

- **Build and link:** follow the stubs in `tests/video/vid_gb1024_test.c:103-300` (timer, `mem_mapping_*`, `io_*`, `xga_*`, `video_*`). Link `vid_svga.c`, `vid_svga_render.c` and the reference copies. Register it in `tests/video/CMakeLists.txt` as `add_test(NAME Svga.Core ...)`.
- **Run it locally.** CI does not run `ctest` (no `BUILD_TESTING` in `.github/workflows/`): `cmake -DBUILD_TESTING=ON …` then `ctest -R '^Svga\.'`.
- **Inputs:** a deterministic random-state generator (a fixed list of seeds, about 20k cases per function). The renderers get two copies of the same `svga_t` and VRAM, one for the reference and one for the code under test.

**Renderer cases**

- The state generator varies these fields:
  - `hdisp` (including values that are not multiples of 4 or 8), `scrollcache` 0–8, `x_add`
  - `memaddr`: aligned, unaligned, and within one line of the VRAM end, so the line wraps
  - `vram_display_mask` (1, 2, 4 and 8 MB)
  - `force_old_addr`, `packed_chain4`, `packed_4bpp`, `ati_4color`, `half_pixel`
  - `render_line_offset` (−2, 0, +2)
  - `crtc[0x14]`, `crtc[0x17]` (all address-mode bits), `seqregs[1]`, `gdcreg[5]`, `force_shifter_bypass`
  - `plane_mask`, `attrregs[0x10]` (blink bits), `blink`, `disable_blink`
  - `dac_mask`, `lut_map`, `conv_16to32` (the default, plus a stub that mimics a card hook)
  - `remap_required`: through `svga_recalc_remap_func`
- **Before each call:** fill every target line with a sentinel pattern.
- **After each call, compare:**
  - all 2048 entries of the line, plus the lines above and below it
  - `memaddr`, `firstline_draw`, `lastline_draw`
  - the moved `col` state (B1)

**Memory cases**

- The state generator varies these fields:
  - `writemode` 0–5 (4/5 through a `ven_write` stub that records its calls)
  - `gdcreg[0]`, `gdcreg[1]`, `gdcreg[3]`, `gdcreg[4]`, `gdcreg[5]`, `gdcreg[6]`, `gdcreg[8]`
  - `set_reset_disabled`, `writemask`, `seqregs[2]`
  - `adv_flags` combinations: none, `ADDR_BY8`, `ADDR_BY8|EXT_WRITE`, `ADDR_BY8|EXT_WRITE|LATCH8`, `ADDR_BY16`, and `LATCH8` without `ADDR_BY8`
  - `chain4`, `packed_chain4`, `force_old_addr`, `fb_only`, `chain2_write`, `chain2_read`, `chain2_page_select`
  - `linear` 0/1, `miscout`, `decode_mask`
  - `translate_address`: NULL, identity, and copies of ET4000 / Mach64 / Mach32 style translators
  - the latch contents, `readmode`, `colourcompare`, `colournocare`
  - addresses near `vram_max`
- **After each byte, word and dword write, compare:** all of VRAM, `changedvram`, `fullchange`, `gdcreg[]`, the latch, the `ven_write` call log and `cycles`.
- **After each read, compare:** the return value and the latch.

### A3. `svga_render_benchmark` (`tests/video/vid_svga_render_benchmark.c`)

- **Naming:** this follows the `tests/README.md` convention.
- **Renderer timings:** high-res and low-res renderers in 8/15/16/24/32bpp at 640×480, 1024×768 and 1600×1200, with the redraw flag forced on.
- **Write throughput:** each write mode and raster op in planar, chain-4 and Mode X layouts; byte, word and dword sizes.
- **Output:** print ms per frame and million writes per second. Commit the baseline numbers in the PR description.

---

## Phase B: Item 1, 8bpp fast path in `svga_render_indexed_gfx` (`vid_svga_render.c:730`)

### B1. Move the shared statics into `svga_t`

- **Graphics renderer:** `static uint32_t col, col2` (`:821-822`) becomes `svga->gfx_col` and `svga->gfx_col2`.
- **Text renderer:** `static uint32_t col` in `svga_render_text_80` (`:243`) becomes `svga->text_col`. Check `text_40` and `ksc5601` for the same pattern.
- **Result:** a single card behaves exactly as before. With several cards, the state stops leaking between monitors.
- **Note on the value's meaning:** in the non-half-pixel 8bpp path, `col` stores a palette RGB value (`col = p0`). The next half-pixel line then uses it as an index. That's odd but must be kept; see "Bugs to fix separately".

### B2. Restructure the function

Change it to: setup → shared prefix (`render_line_offset > 0`) → choose a loop → shared suffix (`render_line_offset < 0`).

- **The existing low-res fast path moves into the new structure.** Today it sits at `:824` and returns early.
- **Line offset:** the fast path then also works when `render_line_offset != 0`.

### B3. When the fast path applies

All of these must hold:

- `combine8bits && shift4bit && !svga->ati_4color && !svga->packed_4bpp && !svga->half_pixel`
- `loadevery == 1 && incevery == 1`
- Addressing:
  - with `force_old_addr`: `incbypow2 == 0 && (crtc[0x17] & 3) == 3`, and the source is `(memaddr & ~3)`
  - without it: `!remap_required`, and the source is `memaddr`

Plane mask and blink do not need to be excluded:

- **One masking step per 32-bit word:** apply today's expression with precomputed constants: `out = ((e & A) | ((e | B) & C)) ^ D`, where `A = planemask & ~blinkmask`, `B = ~planemask`, `C = blinkmask & blinkval` and `D = blinkmask`.
- **Common case:** when `A == ~0` and `C == D == 0`, use a separate plain loop that skips this step.

### B4. Loop shape (must match today's count and advance)

- **Iterations:** `iters = (hdisp + scrollcache) / charwidth + 1` (the current loop is `x <= n`), with `charwidth = 4` (high-res) or `8` (low-res).
- **Output per iteration:** 4 source bytes become `4 * dotwidth` pixels, each `map8[byte & dac_mask]` (doubled in low-res).
- **Address advance:** `memaddr = (memaddr + 4 * iters) & vram_display_mask`. This equals today's per-step masking because the mask is 2^k − 1.
- **No wrap** (`(src & mask) + 4 * iters <= mask + 1`): a contiguous loop over `vram + src` with `restrict` pointers.
- **Wrap:** a loop per 4-byte group that masks each address. Reads of up to 3 bytes past the mask stay inside the 4 KB of spare VRAM, as they do today.
- **`gfx_col`:** after the loop it holds the last emitted palette value, matching today's `col = p0`.

### B5. Expected result and checks

- **Expected:** 8bpp high-res drops from about 3.0 to about 0.4 ms per frame.
- **Checks:** A2 renderer cases, A3 numbers, and the manual matrix in phase E.

---

## Phase C: Items 2 and 3, direct-colour renderers

Functions:

- `svga_render_15bpp_{lowres,highres}`, `16bpp_{lowres,highres}`
- `24bpp_{lowres,highres}`, `32bpp_{lowres,highres}`
- `ABGR8888_highres`, `RGBA8888_highres`
- optional: `15bpp_mix_*`

### C1. Copy fields into locals (item 2)

- **At the top of each draw block, copy into locals:** `vram`, `vram_display_mask`, `n = hdisp + scrollcache`, `memaddr`, the output pointer `p` (as `uint32_t *restrict`), and the colour table or LUT state.
- **`memaddr`:** write it back once at the end.
- **Remap path:** keep the per-iteration `remap_func` call, but with the fields in locals.

### C2. Default 15/16bpp colour conversion without the hook (item 3)

- **Move the function:** move `svga_conv_16to32` from `vid_svga.c:2010` into `vid_svga_render.c` and declare it in `vid_svga.h`.
  - Test targets that link only the renderer already define `video_15to32` and `video_16to32`, so nothing new is needed at link time.
- **Per line:** `tbl = (svga->conv_16to32 == svga_conv_16to32) ? (bpp15 ? video_15to32 : video_16to32) : NULL`.
  - With `tbl`: `p[x] = tbl[src16[x]]`.
  - Otherwise: keep the indirect call, with the fields in locals.
- **Cards that keep the slower path:** Mach64, MGA/TVP3026, Banshee, Rage 128, CT69000, SiS 6306, S3+TVP3026. Giving them a 64K table later is a possible follow-up.

### C3. 24/32bpp LUT check once per line (item 3)

- **Add an inline helper:** `static inline svga_lut_apply(const uint32_t *pallook, uint32_t v)` in `vid_svga_render.c`. `svga_lookup_lut_ram` stays exported for the card drivers that call it (`vid_mga.c:6597`, `vid_s3_savage.c:736`, `vid_chips_69000.c:3044`).
- **Test `lut_map` once per line:**
  - Without a LUT, 32bpp becomes `p[x] = src32[x] & 0xffffff`, which vectorises.
  - The same applies to the 24bpp unpack and the ABGR/RGBA swizzles.
- **Precedent:** `rage128_render_32bpp_fast` (`vid_ati_rage128_display.c:1209-1240`) already does this for 32bpp and falls back to the core renderer. After C3 it can be simplified or deleted (follow-up).

### C4. Contiguous fast loop with a wrap fallback

- **No wrap:** the line uses a plain pointer.
- **Wrap:** keep today's per-pixel `& vram_display_mask`.
- **Pixel counts and address advances to keep** (the A2 tests catch any mismatch; work out the low-res ones while implementing):
  - 16bpp high-res, direct and `force_old_addr`: `8 * (n / 8 + 1)` pixels, advance 2 bytes per pixel.
  - 16bpp high-res, remap: `2 * (n / 2 + 1)` pixels, advance 4 bytes per 2 pixels.
  - 24bpp high-res: `4 * (n / 4 + 1)` pixels, advance 12 bytes per 4 pixels.
  - 32bpp high-res, direct and remap: `n + 1` pixels, advance 4 bytes per pixel.
  - 32bpp high-res, `force_old_addr`: `n + 1` pixels, but the advance is **4 bytes per line** (`:2284`, quirk to keep).

### C5. Expected result

16bpp drops from about 1.0 to about 0.3 ms per frame, and 32bpp from about 0.7 to about 0.27.

---

## Phase D: Item 4, write and read path (`vid_svga.c`)

### D1. Check for XGA at the call site

- **Helpers:** add `static inline svga_xga_write_probe()` and `svga_xga_read_probe()`, which call `xga_write_test` / `xga_read_test` only when `xga_active && svga->xga`.
- **Why this is safe:** both callees start with exactly that check (`vid_xga.c:2972`, `:3092`). The read result is already thrown away.
- **Call sites:**
  - `svga_write_common:2208`, `svga_read_common`, `svga_write_planar`
  - the fast paths of `svga_writew/l_common` and `svga_readw/l_common`

### D2. Plane-mask tables

- **Tables:**
  - `svga_expand8[256]` (`uint64_t`): bit i becomes byte i = `0xff`. The low 32 bits give the 4-plane case.
  - `svga_bitrev8[256]`: for the reversed mask used with `EXT_WRITE|ADDR_BY8`, where plane i maps to bit 7−i.
- **How to build them:** generate at compile time with macros, or fill once in `svga_init`.

### D3. Word-at-a-time latched write (replaces the plane loops in `svga_write_common:2273-2391`)

The address decode is unchanged, and the `!writemask2 && writemode < 4` early return is kept. Then, with W = 32 bits (4 planes) or 64 bits (`LATCH8`):

**Plane mask**

`pm = expand(rev ? bitrev8(wm2) : wm2)`, limited to the planes in use.

**Value per write mode**

| Mode | Value |
|---|---|
| 0 (plain: `gdcreg[8]==0xff`, no raster op, set/reset off or disabled) | `res = rot(val) * 0x0101…` |
| 0 (other) | `vall = (rot(val)*0x0101… & ~sre) \| (srv & sre)`, `m = gdcreg[8]` |
| 1 | `res = latch` |
| 2 | `vall = expand(val)`, `m = gdcreg[8]` (today's early-return branch is the same as the Set op) |
| 3 | `vall = expand(gdcreg[0])`, `m = gdcreg[8] & rot(val)`. Use a local instead of temporarily changing `gdcreg[8]` |
| ≥4 | `ven_write`, unchanged |

- `sre = expand(gdcreg[1])` and `srv = expand(gdcreg[0])`.
- **Quirk to keep:** non-plain mode 0 applies set/reset even when `set_reset_disabled` is set (today's code and `svga_write_planar` both do this).

**Raster op on W bits, with `M = m * 0x0101…`**

| Op | Result |
|---|---|
| Set | `(vall & M) \| (latch & ~M)` |
| AND | `(vall \| ~M) & latch` |
| OR | `(vall & M) \| latch` |
| XOR | `(vall & M) ^ latch` |

**Store**

- If `pm == ~0`: store `res` directly. Otherwise: `old = load; store (old & ~pm) | (res & pm)`.
- Use `memcpy` for the load and store; compilers emit a single `mov`.
- **Alignment guard:** if `addr & (W/8 − 1)`, fall back to the current byte loop, kept as a static helper. This covers `translate_address` results, and `LATCH8` without `ADDR_BY8` (where `addr &= ~3` means today's `addr | i` overlaps).

**Side effects**

- **Uses only locals:** this also fixes the reload problem from item 2, since every VRAM store used to force `adv_flags`, `gdcreg[8]` and the latch to be read again.
- **Removes undefined behaviour:** `__builtin_ctzg(0)` / `clzg(0)` at `:2260-2266` when `writemask2 == 0` in write modes ≥4.

### D4. `svga_write_planar` (`:2746`) uses the D3 core

This is the 4-plane, normal-mask case only. Keep its address decode, which already uses locals.

### D5. Read mode 1 (`:2472`)

```c
uint64_t x = (latch ^ expand(colourcompare)) & expand(colournocare & ((1u << count) - 1));
if (count == 8) x |= x >> 32;
x |= x >> 16; x |= x >> 8;
ret = ~x & 0xff;
```

- **Latch load:** load it with one 32/64-bit load as well, using the same alignment guard.

### D6. Expected result

- **Benchmark:** a large speed-up on the slow (planar, latched, raster-op) path in A3.
- **In the emulator:** the overall effect depends on the workload. Measure with `perf` on a 16-colour Windows 3.x session and a planar or Mode X DOS game before and after.

---

## Phase E: Checks in the emulator (manual, before the PR)

**Method:** take raw screenshots before and after, with `SVGA_NO_FAST_PATHS` as the "before" build, and require identical pixels for each case.

| Area | Cases |
|---|---|
| Text | 80/40 columns, blink on/off, cursor, 9-dot mode, plane mask |
| EGA/VGA planar | 16-colour (write modes 0/2/3, raster ops), Windows 3.x VGA driver, Mode X, mode 13h, panning/split screen |
| SVGA 8bpp | S3 Trio64, Cirrus 5434/5446 (`LATCH8`/`EXT_WRITE`), ET4000 (`translate_address`), Mach64 |
| SVGA 15/16/24/32bpp | Default hook (S3 Trio), card hooks (Mach64, MGA, Banshee, Rage 128), gamma LUT on/off |
| Multi-monitor | Two SVGA cards at the same time (checks B1) |

**`perf`:** measure the share of `svga_poll` and `svga_render_*` on an idle desktop and while scrolling, before and after.

---

## Commit order

1. `tests: SVGA core reference snapshot, differential test and benchmark` (A1–A3)
2. `svga render: keep pixel-shifter state per card` (B1)
3. `svga render: fast path for packed 8bpp lines` (B2–B4)
4. `svga render: fix truncated remap address in 24bpp` (a fix, see below; before C)
5. `svga render: direct-colour renderers without per-pixel hooks` (C1–C4)
6. `svga: check for XGA before calling its memory probes` (D1)
7. `svga: word-at-a-time latched writes` (D2–D4)
8. `svga: word-at-a-time colour compare` (D5)

Each commit runs `ctest -R '^Svga\.'` and the existing video tests (`S3.*`, `GB1024*`, `VideoInput.CaptureCards`), and records the A3 numbers.

## Bugs to fix separately (behaviour changes, not in the optimisation commits)

- **24bpp high-res remap path truncates the address:** `uint8_t addr` (`vid_svga_render.c:2119`) cuts the remapped address to 8 bits. Change it to `uint32_t` (commit 4, with its own test).
- **32bpp high-res `force_old_addr` advances `memaddr` by 4 bytes per line (`:2284`)** instead of by the line width.
- **The dirty check looks at only 2 dirty pages (4 KB each) per line.** Lines over 4 KB (32bpp at 1280 wide and up) can cover 3 pages, so the end of the line can stay stale. Work out the page range from the line's byte length.
- **`col` carries a palette RGB value into the next half-pixel line** (B1 note).
- **Non-plain write mode 0 applies set/reset even with `set_reset_disabled`.** Check whether that's intended.

## Risks

- **Pixel count past `hdisp`:** the sentinel and whole-line comparison in A2 catches this.
- **Card drivers that call core renderers directly** (around 119 call sites) or wrap them (Rage 128): they get the same functions, so phase E checks them.
- **MSVC:** check that `restrict` and `_Static_assert` compile in the MSVC build, or use `__restrict` as `video.c:83` does.
- **The reference snapshot goes stale:** it is frozen on purpose. Delete it once the fast paths have been in use for a while, or keep it as the oracle for later work.
