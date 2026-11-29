/* SPDX-License-Identifier: GPL-2.0-or-later */
/* The original rust-dos Vérité regression cases, ported with the core. */

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Include the interpreter and pixel engine for their private arithmetic tests. */
#include "../../src/video/verite/risc.c"
#include "../../src/video/verite/pixel.c"
#include "../../src/video/verite/pixel_jit_x64.c"
#include "../../src/video/verite/pixel_jit_arm64.c"

#define HALT               0x6d000000U
#define INS(op, d, s2, s1) (((uint32_t) (op) << 24) | ((uint32_t) (d) << 16) | ((uint32_t) (s2) << 8) | (uint8_t) (s1))
#define IMM(op, d, n)      (INS(op, d, 0, 0) | (uint16_t) (n))
#define COUNT(a)           (sizeof(a) / sizeof((a)[0]))
#ifdef VERITE_JIT_ARM64
#    define JIT_NAME "AArch64"
#else
#    define JIT_NAME "x86-64"
#endif

typedef struct {
    verite_core  *core;
    verite_memory mem;
    uint32_t      ram[256];
    struct {
        uint8_t  port, len;
        uint32_t value;
    } writes[32];
    unsigned write_count;
} fixture;

static uint32_t
board_read(void *opaque, uint8_t port, uint8_t len)
{
    (void) opaque;
    (void) port;
    (void) len;
    return 0;
}

static void
board_write(void *opaque, uint8_t port, uint32_t value, uint8_t len)
{
    fixture *f = opaque;
    unsigned i = f->write_count++;
    assert(i < COUNT(f->writes));
    f->writes[i].port  = port;
    f->writes[i].len   = len;
    f->writes[i].value = value;
}

static uint32_t
board_dma(void *opaque, uint32_t addr)
{
    fixture *f = opaque;
    return addr / 4 < COUNT(f->ram) ? f->ram[addr / 4] : 0;
}

static const verite_board board = { board_read, board_write, board_dma };

static fixture
machine(const uint32_t *program, size_t count, uint32_t addr)
{
    fixture f = {
        .core = verite_core_new(), .mem = { calloc(1, 1 << 20), (1 << 20) - 1 }
    };
    assert(f.core && f.mem.data);
    for (size_t i = 0; i < count; i++)
        mem_write32(f.mem, addr + 4 * (uint32_t) i, program[i]);
    f.core->regs[VIO_DEBUG] = 0;
    f.core->pc              = addr;
    f.core->npc             = risc_next(addr);
    return f;
}

static void
done(fixture *f)
{
    verite_core_free(f->core);
    free(f->mem.data);
}

static void
run_core(fixture *f)
{
    verite_core_run(f->core, f->core->last_ns + 400000, f->mem.data, f->mem.mask + 1, &board, f);
}

static void
write_io(fixture *f, uint8_t reg, unsigned len, uint32_t value)
{
    verite_core_write(f->core, reg, value, len, f->mem.data, f->mem.mask + 1, &board, f);
}

static uint32_t
read_io(fixture *f, uint8_t reg, unsigned len)
{
    return verite_core_read(f->core, reg, len, f->mem.data, f->mem.mask + 1);
}

static void
force(fixture *f, uint32_t ir)
{
    write_io(f, VIO_STATE_INDEX, 1, 0x80);
    write_io(f, VIO_STATE_DATA, 4, ir);
    write_io(f, VIO_DEBUG, 1, VDEBUG_HOLD | VDEBUG_STEP);
    assert(read_io(f, VIO_DEBUG, 1) == VDEBUG_HOLD);
}

static void
dram_precharge_and_refresh(void)
{
    const uint32_t program[] = { 0, 0, HALT };
    fixture f = machine(program, COUNT(program), 0xffc);
    verite_core_set_precharge(f.core, 1);

    assert(risc_step(f.core, false, 0, f.mem, (verite_bus) { &board, &f }));
    assert(f.core->timer == 2);
    assert(risc_step(f.core, false, 0, f.mem, (verite_bus) { &board, &f }));
    assert(f.core->timer == 4);

    verite_core_refresh(f.core, 2);
    assert(f.core->timer == 6 && f.core->credit == -2);
    assert(risc_step(f.core, false, 0, f.mem, (verite_bus) { &board, &f }));
    assert(f.core->timer == 8 && f.core->halted);
    done(&f);
}

static void
alu_and_delay_slots(void)
{
    const uint32_t program[] = {
        IMM(0x76, 128, 0x1234), IMM(0x77, 129, 0x8000), INS(0x10, 130, 128, 129),
        INS(0x46, 131, 129, 4), INS(0x47, 132, 129, 4), INS(0x61, 0, 3, 128),
        INS(0, 133, 0, 7), INS(0, 134, 0, 1), INS(0, 135, 0, 2),
        INS(0x13, 136, 128, 133), HALT
    };
    fixture f = machine(program, COUNT(program), 0x1000);
    run_core(&f);
    assert(f.core->halted && (f.core->intr & VINTR_HALT));
    assert(f.core->reg[130] == 0x80001234 && f.core->reg[131] == 0xf8000000);
    assert(f.core->reg[132] == 0x08000000 && f.core->reg[133] == 7);
    assert(!f.core->reg[134] && !f.core->reg[135] && f.core->reg[136] == 7U - 0x1234);
    done(&f);
}

static void
vector_register_pairs(void)
{
    const uint32_t program[] = {
        IMM(0x76, 128, 10), IMM(0x76, 129, 20), IMM(0x76, 130, 1), IMM(0x76, 131, 2),
        INS(0x20, 132, 128, 130), INS(0x30, 134, 128, 131), INS(0xc0, 136, 0, 3), HALT
    };
    const uint32_t expected[] = { 11, 22, 12, 22, 0x80000000, 0 };
    fixture        f          = machine(program, COUNT(program), 0);
    run_core(&f);
    assert(!memcmp(f.core->reg + 132, expected, sizeof(expected)));
    done(&f);
}

static void
link_addresses(void)
{
    const uint32_t program[] = { INS(0x6b, 128, 0, 0), 0x6e000004, 0, HALT, INS(0x6f, 129, 0, 254), 0 };
    fixture        f         = machine(program, COUNT(program), 0);
    run_core(&f);
    assert(f.core->reg[128] == 8 && f.core->reg[254] == 0xc && f.core->reg[129] == 0x18);
    assert(f.core->halted && f.core->pc == 0xc);
    done(&f);
}

static void
memory_byte_order(void)
{
    const uint32_t program[] = {
        IMM(0x77, 128, 0x1122), INS(0x4b, 128, 128, 0x33), INS(0, 128, 128, 0x44),
        IMM(0x76, 129, 0x800), 0x7a008081, 0x70820181, 0x71830181, 0x78010081, HALT
    };
    fixture f = machine(program, COUNT(program), 0);
    run_core(&f);
    assert(f.core->reg[128] == 0x11223344 && f.core->reg[130] == 0x22 && f.core->reg[131] == 0x3344);
    assert(!memcmp(f.mem.data + 0x800, "\x44\x33\x00\x11", 4));
    done(&f);
}

static void
fifo_stall(void)
{
    const uint32_t program[] = { INS(0x10, 128, 0, 33), INS(0, 33, 128, 1), HALT };
    fixture        f         = machine(program, COUNT(program), 0);
    run_core(&f);
    assert(f.core->stalled && (read_io(&f, VIO_STATUS, 1) & 0x10));
    write_io(&f, VIO_FIFO, 4, 41);
    run_core(&f);
    assert(f.core->halted && read_io(&f, VIO_FIFO_OUT_VALID, 1) == 1);
    assert(read_io(&f, VIO_FIFO, 4) == 42 && !read_io(&f, VIO_FIFO_OUT_VALID, 1));
    done(&f);
}

static void
host_forced_instructions(void)
{
    fixture f = machine(NULL, 0, 0);
    write_io(&f, VIO_DEBUG, 1, VDEBUG_SOFT_RESET | VDEBUG_HOLD);
    write_io(&f, VIO_DEBUG, 1, VDEBUG_HOLD);
    assert(f.core->pc == RESET_PC);
    force(&f, 0x76fe0800);
    force(&f, 0x77ff1234);
    force(&f, 0x4bffff56);
    force(&f, 0x00ffff78);
    force(&f, 0x7a00fffe);
    assert(mem_read32(f.mem, 0x800) == 0x12345678);
    write_io(&f, VIO_STATE_DATA, 4, 0x100000ff);
    write_io(&f, VIO_STATE_INDEX, 1, 0x82);
    assert(read_io(&f, VIO_STATE_DATA, 4) == 0x12345678);
    force(&f, 0x6c000200);
    force(&f, 0);
    write_io(&f, VIO_STATE_INDEX, 1, 0x81);
    assert(read_io(&f, VIO_STATE_DATA, 4) == 0x800);
    done(&f);
}

static void
reciprocal_seed(void)
{
    const uint32_t program[] = { IMM(0x76, 129, 4), INS(0x42, 128, 129, 0), INS(0x42, 130, 129, 2), HALT };
    fixture        f         = machine(program, COUNT(program), 0);
    run_core(&f);
    assert(f.core->scale == 3 && f.core->seed_index == 4096);
    assert(f.core->reg[128] == 0x0ffd4000 && f.core->reg[130] == 0x3ff50000);
    risc_seed_q(f.core, 0x15ddb16e);
    assert(f.core->seed == 0x5da60000 && f.core->scale == 29 && f.core->pe.q == 0x15ddb16e);
    risc_seed_q(f.core, UINT32_MAX);
    assert(f.core->seed == 0x40000000 && f.core->scale == 32 && f.core->seed_index == 8191);
    risc_seed_q(f.core, 0);
    assert(f.core->seed == 0x7fea0000 && !f.core->scale && !f.core->pe.q);
    done(&f);
}

static void
dma_list(void)
{
    const uint32_t program[]  = { INS(0x10, 128, 0, 33), INS(0x10, 129, 0, 33), INS(0x10, 130, 0, 33), HALT };
    const uint32_t expected[] = { 0x44332211, 0x02000000, 0x03000000 };
    fixture        f          = machine(program, COUNT(program), 0);
    f.ram[0x40]               = 0x200;
    f.ram[0x41]               = 13;
    f.ram[0x80]               = 0x11223344;
    f.ram[0x81]               = 2;
    f.ram[0x82]               = 3;
    write_io(&f, VIO_MODE, 1, VMODE_DMA);
    write_io(&f, VIO_DMA_CMD_PTR, 4, 0x100);
    run_core(&f);
    assert(f.core->halted && !f.core->dma.busy && (f.core->intr & VINTR_DMA));
    assert(!memcmp(f.core->reg + 128, expected, sizeof(expected)));
    done(&f);
}

static void
sixteen_bit(verite_core *c)
{
    c->pe.dst_fmt  = 4;
    c->pe.stride   = 0x0300;
    c->pe.dst_base = 0x10000;
}

static void
parallel_fill(void)
{
    const uint32_t program[] = {
        IMM(0x77, 128, 3), IMM(0x77, 129, 2), INS(0xd8, 140, 128, 0),
        IMM(0x77, 130, 5), INS(0xd7, 142, 130, 0), INS(0xe1, 144, 146, 148), HALT
    };
    fixture f = machine(program, COUNT(program), 0);
    sixteen_bit(f.core);
    f.core->pe.fg = 0xf800f800;
    run_core(&f);
    for (unsigned x = 2; x <= 8; x++)
        assert(mem_read16(f.mem, 0x10800 + 2 * x) == (x >= 3 && x <= 7 ? 0xf800U : 0));
    assert(!f.core->pe.cnt && f.core->drew);
    done(&f);
}

static void
parallel_xor_blit(void)
{
    fixture f = machine(NULL, 0, 0);
    sixteen_bit(f.core);
    pixel_engine *pe = &f.core->pe;
    pe->stride       = 0x0303;
    pe->src_base     = 0x20000;
    pe->src_mode     = 1 << 4;
    for (unsigned x = 0; x < 4; x++) {
        mem_write16(f.mem, 0x20000 + 2 * x, 0x100 + x);
        mem_write16(f.mem, 0x10000 + 2 * x, 0xff);
    }
    pe->dst_mode = 6;
    pe->cnt      = 4;
    pixel_set(pe, P_U, 0);
    pixel_draw_parallel(f.core, 0xe1, 200, 202, 204, f.mem);
    for (unsigned x = 0; x < 4; x++)
        assert(mem_read16(f.mem, 0x10000 + 2 * x) == ((0x100 + x) ^ 0xff));

    pe->dst_mode |= DST_READ_DISABLE;
    pe->dst_color = 0x11223344;
    for (unsigned x = 0; x < 4; x++)
        pixel_parallel(f.core, x, 0, x, 0, f.mem);
    for (unsigned x = 0; x < 4; x++)
        assert(mem_read16(f.mem, 0x10000 + 2 * x) == ((0x100 + x) ^ (x & 1 ? 0x3344 : 0x1122)));
    done(&f);
}

static void
parameter_iteration(void)
{
    fixture f = machine(NULL, 0, 0);
    sixteen_bit(f.core);
    pixel_engine *pe = &f.core->pe;
    pe->dst_fmt      = 0xc;
    pe->stride       = 0x0400;
    pe->drawctl      = 6;
    f.core->reg[161] = 10 << 16;
    f.core->reg[176] = 1 << 16;
    f.core->reg[177] = 20 << 16;
    pe->cnt          = 3;
    pixel_draw_param(f.core, 0xf3, 192, 160, 176, f.mem);
    assert(mem_read32(f.mem, 0x10000) == 0xff0a0000);
    assert(mem_read32(f.mem, 0x10004) == 0xff1e0000);
    assert(mem_read32(f.mem, 0x10008) == 0xff320000 && !pe->cnt);
    assert(f.core->reg[192] == 3U << 16 && f.core->reg[193] == 70U << 16);
    pe->cnt = 1;
    pixel_draw_param(f.core, 0xf0, 192, 160, 176, f.mem);
    assert(f.core->reg[192] == 1U << 16 && f.core->reg[193] == 30U << 16);
    done(&f);
}

static void
five_pair_alignment(void)
{
    fixture f = machine(NULL, 0, 0);
    sixteen_bit(f.core);
    f.core->pe.dst_fmt = 0xc;
    f.core->pe.drawctl = 6 | (1 << 4) | (5 << 9) | (5 << 13);
    f.core->reg[161]   = 20 << 16;
    f.core->reg[163]   = 255 << 16;
    f.core->reg[168]   = 40 << 16;
    f.core->reg[169]   = 60 << 16;
    for (unsigned k = 0; k < 10; k++)
        f.core->reg[176 + k] = (k + 1) << 16;
    f.core->pe.cnt = 1;
    pixel_draw_param(f.core, 0xfc, 199, 167, 183, f.mem);
    assert(mem_read32(f.mem, 0x10000) == 0xff14283c && !f.core->pe.cnt);
    assert(f.core->reg[192] == 1U << 16 && f.core->reg[193] == 22U << 16);
    assert(f.core->reg[200] == 49U << 16 && f.core->reg[201] == 70U << 16);

    /* A fully clipped repeated draw still writes the whole overlapping group. */
    f.core->pe.scissor_x = 0;
    f.core->pe.cnt = 3;
    f.core->reg[176] = UINT32_MAX;
    pixel_draw_param(f.core, 0xfd, 167, 167, 183, f.mem);
    assert(!f.core->pe.cnt && f.core->reg[160] == UINT32_MAX - 2);
    assert(f.core->reg[161] == 26U << 16 && f.core->reg[169] == 90U << 16);
    pixel_draw_param(f.core, 0xfd, 167, 167, 183, f.mem);
    assert(f.core->reg[160] == UINT32_MAX - 2 && f.core->reg[169] == 90U << 16);
    done(&f);
}

static void
draw_fifo_order(void)
{
    fixture f = machine(NULL, 0, 0);
    sixteen_bit(f.core);
    f.core->pe.dst_fmt     = 0xc;
    f.core->pe.drawctl     = 6;
    f.core->pe.cnt         = 1;
    const uint32_t words[] = { verite_bswap(1 << 16), 10 << 16, verite_bswap(2 << 16), 20 << 16 };
    for (unsigned i = 0; i < COUNT(words); i++)
        write_io(&f, VIO_FIFO, 4, words[i]);
    pixel_draw_param(f.core, 0xf0, 192, 32, 32, f.mem);
    assert(f.core->reg[192] == 3U << 16 && f.core->reg[193] == 30U << 16);
    assert(!f.core->in_count);
    done(&f);
}

static void
texture_masks(void)
{
    fixture f = machine(NULL, 0, 0);
    sixteen_bit(f.core);
    pixel_engine *pe = &f.core->pe;
    pe->src_base     = 0x30000;
    pe->src_mode     = 4 | (1 << 4);
    pe->stride       = 0x0311;
    pe->src_mask     = 0x00030003;
    for (unsigned x = 0; x < 4; x++)
        mem_write16(f.mem, 0x30000 + 2 * x, 0x1000 * (x + 1));
    pixel_set(pe, P_U, 5 << 16);
    pixel_set(pe, P_V, 0);
    pe->cnt = 1;
    pixel_draw_param(f.core, 0xf0, 192, 160, 176, f.mem);
    assert(mem_read16(f.mem, 0x10000) == 0x2000);
    done(&f);
}

static void
perspective_uses_previous_q(void)
{
    fixture f = machine(NULL, 0, 0);
    sixteen_bit(f.core);
    pixel_engine *pe = &f.core->pe;
    pe->src_base     = 0x30000;
    pe->src_mode     = 4 | (1 << 4);
    pe->drawctl      = 5; /* Q and U, with shadow X. */
    pe->cnt          = 2;
    f.core->reg[160] = 2U << 24;
    f.core->reg[161] = 2U << 16;
    mem_write16(f.mem, 0x30002, 0x07e0);
    mem_write16(f.mem, 0x30004, 0xf800);

    pixel_draw_param(f.core, 0xf1, 192, 160, 176, f.mem);

    assert(mem_read16(f.mem, 0x10000) == 0xf800);
    assert(mem_read16(f.mem, 0x10002) == 0x07e0);
    assert(pe->q == (2U << 24) && pe->x_shadow == (2 << 16) && !pe->cnt);
    done(&f);
}

static void
perspective_span_swapped_uv(void)
{
    fixture f = machine(NULL, 0, 0);
    sixteen_bit(f.core);
    pixel_engine *pe = &f.core->pe;
    pe->src_base     = 0x30000;
    pe->src_mode     = 4 | (1 << 4) | SRC_SWAP_UV | SRC_Z_SCISSOR;
    pe->src_mask     = 0x00030001;
    pe->stride       = 0x0414;
    pe->drawctl      = 0xd5; /* Q/U and Z/V, with shadow X. */
    pe->x_shadow     = 3 << 16;
    pe->x_dir        = true;
    pe->cnt          = 3;
    f.core->reg[160]  = 2U << 24;
    f.core->reg[161]  = 2U << 16;
    f.core->reg[163]  = 3U << 16;
    f.core->reg[176]  = 1U << 24;
    f.core->reg[177]  = 1U << 16;
    f.core->reg[178]  = 1U << 26;
    f.core->reg[179]  = 1U << 16;
    mem_write16(f.mem, 0x30000 + 42, 0xf800);
    mem_write16(f.mem, 0x30000 + 20, 0x07e0);
    mem_write16(f.mem, 0x10002, 0x1111);

    pixel_draw_param(f.core, 0xf3, 192, 160, 176, f.mem);

    assert(mem_read16(f.mem, 0x10006) == 0xf800);
    assert(mem_read16(f.mem, 0x10004) == 0x07e0);
    assert(mem_read16(f.mem, 0x10002) == 0x1111);
    assert(pe->u_mask == 1 && pe->v_mask == 3);
    assert(pe->u == (5 << 16) && pe->v == (4 << 16));
    assert(pe->z == (1 << 27) && pe->z_ovf);
    assert(pe->q == (4U << 24) && !pe->x_shadow && !pe->cnt);
    done(&f);
}

static void
palette_loader(void)
{
    const uint32_t program[] = {
        0x77a0ffe0, 0x4ba0a005, 0x00a0a080, 0x10a10021, 0x47a2a110,
        0x7800a2a0, 0x14a1a109, 0x600005a1, 0, 0x10a30021,
        0x01a1a101, 0x61fffda1, 0x7a02a3a0, 0x6f0000fe, 0, HALT, HALT
    };
    const uint8_t rgb[] = { 0x11, 0x22, 0x33, 0x44, 0x55, 0x66 };
    fixture       f     = machine(program, COUNT(program), 0);
    f.core->reg[254]    = 60;
    write_io(&f, VIO_FIFO, 4, 5 << 16 | 2);
    write_io(&f, VIO_FIFO, 4, 0x00112233);
    write_io(&f, VIO_FIFO, 4, 0x00445566);
    run_core(&f);
    assert(f.core->halted && f.write_count == 7);
    assert(f.writes[0].port == 0xb0 && f.writes[0].value == 5 && f.writes[0].len == 1);
    for (unsigned i = 0; i < COUNT(rgb); i++)
        assert(f.writes[i + 1].port == 0xb1 && f.writes[i + 1].value == rgb[i] && f.writes[i + 1].len == 1);
    done(&f);
}

static void
absolute_jumps(void)
{
    assert(risc_absolute(0x200) == 0x800 && risc_absolute(0xfffffc) == RESET_PC);
    assert(risc_next(0x00fffffc) == 0 && risc_next(0xfffffffc) == 0xff000000);
}

static uint32_t
float_bits(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static void
float_conversion(void)
{
    assert(f2i(float_bits(1.75f), 0) == 1);
    assert(f2i(float_bits(-1.25f), 0) == (uint32_t) -2);
    assert(f2i(float_bits(1.5f), 16) == 0x18000);
    assert(f2i(float_bits(1e20f), 0) == INT32_MAX);
}

static void
signed_products(void)
{
    assert(alu(0x1a, 0x00020000, 0x00030000) == 0x00060000);
    assert(alu(0x18, (uint32_t) -3, 5) == (uint32_t) -15);
    assert(alu(0x1c, 0x80000000, 0x80000000) == 0x40000000);
}

static void
raster_ops(void)
{
    assert(rop(0xc, 0xf0, 0xaa) == 0xf0 && rop(0x6, 0xf0, 0xaa) == 0x5a);
    assert(rop(0x8, 0xf0, 0xaa) == 0xa0 && rop(0xa, 0xf0, 0xaa) == 0xaa);
    assert(!rop_reads(0xc) && !rop_reads(3) && rop_reads(6) && rop_reads(0xa));

    fixture f = machine(NULL, 0, 0);
    pixel_engine *pe = &f.core->pe;
    pe->dst_fmt      = 12;
    pe->dst_mode     = 6 | DST_BGR | DST_READ_DISABLE;
    pe->dst_color    = 0xff123456;
    pe->fg           = 0xff112233;
    pe->pmask        = 0xffffff00;
    mem_write32(f.mem, 0, 0xaabbccdd);
    pixel_span span;
    pixel_span_init(&span, pe, false);
    pixel_full(f.core, 0, 0, &span, f.mem);
    assert(mem_read32(f.mem, 0) == 0x006516dd);
    done(&f);
}

static void
check_color(color c, int32_t r, int32_t g, int32_t b, int32_t a)
{
    assert(c.channel[0] == r && c.channel[1] == g && c.channel[2] == b && c.channel[3] == a);
}

static void
pixel_formats(void)
{
    assert(encode(4, (color) {
                         { 255, 255, 255, 255 }
    },
                  0, false)
           == 0xffff);
    check_color(decode(4, 0xffff, false, false), 255, 255, 255, 255);
    check_color(decode(4, 0xffff, false, true), 248, 252, 248, 255);
    assert(encode(6, (color) {
                         { 255, 0, 0, 255 }
    },
                  0, false)
           == 0xfc00);
    assert(encode(0xc, (color) {
                           { 1, 2, 3, 4 }
    },
                  0, true)
           == 0x04030201);
    check_color(decode(1, 0xe3, false, false), 255, 0, 255, 255);
    check_color(decode(1, 0xc0, true, false), 0, 0, 255, 255);
    assert(encode(1, argb(0xffff00ff), 0, true) == 0xc7);
    static const unsigned bits_list[] = { 2, 3, 4, 5, 6 };
    for (unsigned bi = 0; bi < COUNT(bits_list); bi++) {
        unsigned bits = bits_list[bi];
        unsigned max  = (1U << bits) - 1;
        for (unsigned v = 0; v <= max; v++) {
            assert(widen(v, bits, false) == (int32_t) ((v * 255U + max / 2) / max));
            assert(widen(v, bits, true) == (int32_t) (v << (8 - bits)));
        }
    }
}

static void
dither_before_quantizing(void)
{
    const color c = {
        { 6, 0, 0, 255 }
    };
    assert((encode(4, c, 15, false) >> 11) == 1);
    assert((encode(4, c, 0, false) >> 11) == 0);
}

/* The hoisted copy and fill span matches pixel_parallel() pixel for pixel. */
static void
parallel_copy_matches(void)
{
    static const uint32_t fmts[] = { 1, 2, 4, 6, 12 };
    uint32_t seed = 0x51ed270b;
#define RND() (seed = seed * 1664525U + 1013904223U)
    for (unsigned round = 0; round < 2000; round++) {
        fixture a = machine(NULL, 0, 0), b = machine(NULL, 0, 0);
        for (unsigned i = 0; i < (1u << 20) / 4; i++) {
            uint32_t w = RND();
            mem_write32(a.mem, 4 * i, w);
            mem_write32(b.mem, 4 * i, w);
        }
        pixel_engine pe = a.core->pe;
        pe.dst_fmt   = fmts[RND() % COUNT(fmts)];
        uint32_t textured = RND() % 3, own_fmt = RND() & 1, fmt = fmts[RND() % COUNT(fmts)];
        pe.src_mode       = (textured ? 0x10 : 0) | (own_fmt ? fmt : 0) | (RND() & SRC_NO_PAD);
        pe.dst_mode  = 12;
        pe.dst_base  = RND() & 0x3ffff;
        pe.src_base  = RND() & 0x3ffff;
        pe.stride    = RND() & 0x777777;
        pe.u_mask    = RND() & 0x7ff;
        pe.v_mask    = RND() & 0x7ff;
        pe.scissor_x = (RND() % 64) << 16;
        pe.scissor_x |= RND() % 300;
        pe.scissor_y = (RND() % 64) << 16;
        pe.scissor_y |= RND() % 300;
        pe.x_shadow  = (int32_t) (RND() % 280) << 16;
        pe.x_dir     = RND() & 1;
        pe.y         = (int32_t) (RND() % 280) << 16;
        pe.u         = (int32_t) RND();
        pe.v         = (int32_t) RND();
        pe.fg        = RND();
        pe.pick_hit  = false;
        a.core->pe = b.core->pe = pe;
        unsigned n    = RND() % 40;
        uint32_t step = pe.x_dir ? 0U - 0x10000 : 0x10000;
        assert(pixel_parallel_copy(a.core, n, step, a.mem));
        for (unsigned i = 0; i < n; i++) {
            pixel_engine *q = &b.core->pe;
            pixel_parallel(b.core, q->x_shadow >> 16, q->y >> 16, q->u >> 16, q->v >> 16, b.mem);
            q->x_shadow = (int32_t) ((uint32_t) q->x_shadow + step);
            q->u        = (int32_t) ((uint32_t) q->u + step);
        }
        assert(!memcmp(a.mem.data, b.mem.data, a.mem.mask + 1));
        assert(a.core->pe.x_shadow == b.core->pe.x_shadow && a.core->pe.u == b.core->pe.u);
        assert(a.core->pe.pick_hit == b.core->pe.pick_hit && a.core->drew == b.core->drew);
        done(&a);
        done(&b);
    }
#undef RND
    fixture f = machine(NULL, 0, 0);
    f.core->pe.pat_mode = 0x10000;
    assert(!pixel_parallel_copy(f.core, 1, 0x10000, f.mem));
    f.core->pe.pat_mode = 0;
    f.core->pe.dst_mode = 6;
    assert(!pixel_parallel_copy(f.core, 1, 0x10000, f.mem));
    done(&f);
}

static uint8_t *span_image(void);

static void
parallel_copy_check(fixture *a, fixture *b, const pixel_engine *pe, unsigned n)
{
    uint32_t step = pe->x_dir ? 0U - 0x10000 : 0x10000;
    a->core->pe = b->core->pe = *pe;
    a->core->drew = b->core->drew = false;
    assert(pixel_parallel_copy(a->core, n, step, a->mem));
    for (unsigned i = 0; i < n; i++) {
        pixel_engine *q = &b->core->pe;
        pixel_parallel(b->core, q->x_shadow >> 16, q->y >> 16, q->u >> 16, q->v >> 16, b->mem);
        q->x_shadow = (int32_t) ((uint32_t) q->x_shadow + step);
        q->u        = (int32_t) ((uint32_t) q->u + step);
    }
    assert(!memcmp(a->mem.data, b->mem.data, a->mem.mask + 1));
    assert(a->core->pe.x_shadow == b->core->pe.x_shadow && a->core->pe.u == b->core->pe.u);
    assert(a->core->pe.pick_hit == b->core->pe.pick_hit && a->core->drew == b->core->drew);
}

/* Exercises long fills/blits, all alignments, same-row overlaps, and wrap edge cases. */
static void
parallel_copy_word_paths(void)
{
    static const uint32_t fmts[]     = { 1, 2, 4, 6, 12 };
    static const int32_t  offsets[]  = { -8, -4, -3, -2, -1, 0, 1, 2, 3, 4, 8 };
    static const unsigned lengths[]  = { 0, 1, 3, 17, 64, 257 };
    uint8_t              *image      = span_image();

    fixture a = machine(NULL, 0, 0), b = machine(NULL, 0, 0);
    for (unsigned fi = 0; fi < COUNT(fmts); fi++) {
        uint32_t fmt   = fmts[fi];
        unsigned bytes = fmt_bytes(fmt);
        for (unsigned dir = 0; dir < 2; dir++) {
            for (unsigned align = 0; align < 4; align++) {
                for (unsigned li = 0; li < COUNT(lengths); li++) {
                    unsigned n = lengths[li];
                    /* Solid fill (both clipped and unclipped). */
                    for (unsigned clip = 0; clip < 3; clip++) {
                        memcpy(a.mem.data, image, a.mem.mask + 1);
                        memcpy(b.mem.data, image, b.mem.mask + 1);
                        pixel_engine pe;
                        pixel_reset(&pe);
                        pe.dst_fmt   = fmt;
                        pe.dst_mode  = 12;
                        pe.src_mode  = 0;
                        pe.stride    = 0x0303;
                        pe.dst_base  = 0x10000 + align;
                        pe.scissor_x = clip == 1 ? (10 << 16) | 120 : clip == 2 ? (500 << 16) | 600
                                                                               : (0 << 16) | 512;
                        pe.scissor_y = clip == 2 ? (100 << 16) | 200 : (0 << 16) | 512;
                        pe.x_dir     = dir != 0;
                        pe.x_shadow  = (int32_t) ((dir ? 280 : 4) << 16);
                        pe.y         = 5 << 16;
                        pe.fg        = 0x11223344U + fi * 0x01010101U;
                        parallel_copy_check(&a, &b, &pe, n);
                    }

                    /* Disjoint blit across all alignments. */
                    for (unsigned s_align = 0; s_align < 4; s_align++) {
                        memcpy(a.mem.data, image, a.mem.mask + 1);
                        memcpy(b.mem.data, image, b.mem.mask + 1);
                        pixel_engine pe;
                        pixel_reset(&pe);
                        pe.dst_fmt   = fmt;
                        pe.dst_mode  = 12;
                        pe.src_mode  = 0x10;
                        pe.stride    = 0x0303;
                        pe.dst_base  = 0x20000 + align;
                        pe.src_base  = 0x40000 + s_align;
                        pe.scissor_x = (10 << 16) | 300;
                        pe.scissor_y = (0 << 16) | 512;
                        pe.u_mask    = 0x3ff;
                        pe.v_mask    = 0x3ff;
                        pe.x_dir     = dir != 0;
                        pe.x_shadow  = (int32_t) ((dir ? 280 : 4) << 16);
                        pe.y         = 2 << 16;
                        pe.u         = (dir ? 290 : 3) << 16;
                        pe.v         = 1 << 16;
                        parallel_copy_check(&a, &b, &pe, n);
                    }
                }
            }

            /* Same-row overlapping blits. */
            for (unsigned oi = 0; oi < COUNT(offsets); oi++) {
                int32_t off = offsets[oi];
                memcpy(a.mem.data, image, a.mem.mask + 1);
                memcpy(b.mem.data, image, b.mem.mask + 1);
                pixel_engine pe;
                pixel_reset(&pe);
                pe.dst_fmt   = fmt;
                pe.dst_mode  = 12;
                pe.src_mode  = 0x10;
                pe.stride    = 0x0303;
                pe.dst_base  = 0x20000;
                pe.src_base  = 0x20000;
                pe.scissor_x = (0 << 16) | 512;
                pe.scissor_y = (0 << 16) | 512;
                pe.u_mask    = 0x3ff;
                pe.v_mask    = 0x3ff;
                pe.x_dir     = dir != 0;
                int32_t x0   = dir ? 120 : 20;
                pe.x_shadow  = x0 << 16;
                pe.y         = 4 << 16;
                pe.u         = (x0 + off) << 16;
                pe.v         = 4 << 16;
                parallel_copy_check(&a, &b, &pe, 64);

                /* Also test non-PoT u_mask and u_mask wraparound mid-span. */
                memcpy(a.mem.data, image, a.mem.mask + 1);
                memcpy(b.mem.data, image, b.mem.mask + 1);
                pe.u_mask = 13;
                pe.u      = 10 << 16;
                parallel_copy_check(&a, &b, &pe, 30);

                /* Also test VRAM wraparound and x_shadow wraparound across 32767 -> -32768. */
                memcpy(a.mem.data, image, a.mem.mask + 1);
                memcpy(b.mem.data, image, b.mem.mask + 1);
                pe.src_base = (uint32_t) (a.mem.mask + 1 - 16 * bytes);
                pe.dst_base = (uint32_t) (a.mem.mask + 1 - 16 * bytes);
                pe.u_mask   = 0x3ff;
                pe.x_shadow = 0;
                pe.y        = 0;
                pe.u        = 0;
                pe.v        = 0;
                parallel_copy_check(&a, &b, &pe, 32);

                memcpy(a.mem.data, image, a.mem.mask + 1);
                memcpy(b.mem.data, image, b.mem.mask + 1);
                pe.dst_base = 0x20000;
                pe.src_base = 0x40000;
                pe.x_shadow = dir ? -(32766 << 16) : (32766 << 16);
                parallel_copy_check(&a, &b, &pe, 8);
            }
        }
    }
    done(&a);
    done(&b);
    free(image);
}

static uint32_t span_seed = 0x2545f491;

static uint32_t
span_rand(void)
{
    span_seed ^= span_seed << 13;
    span_seed ^= span_seed >> 17;
    span_seed ^= span_seed << 5;
    return span_seed;
}

/* A plausible value for a parameter and its per-pixel delta. */
static void
span_param(pixel_param param, uint32_t *value, uint32_t *delta)
{
    uint32_t r = span_rand();
    switch (param) {
        case P_X:
        case P_Y:
            *value = ((r % 320) << 16) | (span_rand() & 0xffff);
            *delta = (uint32_t) ((int32_t) (span_rand() % 0x30000) - 0x18000);
            break;
        case P_Q:
            *value = r % 7 == 0 ? span_rand() % 64 : span_rand() % (3U << 24);
            *delta = (uint32_t) ((int32_t) (span_rand() % 0x20000) - 0x10000);
            break;
        case P_U:
        case P_V:
            *value = r % 3 ? span_rand() % (512U << 16) : span_rand();
            *delta = (uint32_t) ((int32_t) (span_rand() % 0x40000) - 0x20000);
            break;
        case P_Z:
            *value = r % 5 ? span_rand() & 0x07ffffff : span_rand();
            *delta = (uint32_t) ((int32_t) (span_rand() % 0x100000) - 0x80000);
            break;
        default:
            *value = (uint32_t) ((int32_t) (r % (320U << 16)) - (32 << 16));
            *delta = (uint32_t) ((int32_t) (span_rand() % 0x40000) - 0x20000);
            break;
    }
}

static const uint8_t span_ops[] = { 0xf0, 0xf1, 0xf2, 0xf3, 0xf8, 0xf9, 0xfa, 0xfb, 0xfc, 0xfd };

/* A random render state and parameter registers 160-185 in both fixtures.
   Returns false for a draw control the engine does not decode. */
static bool
span_state(fixture *a, fixture *b, uint8_t op, bool *native)
{
    static const uint8_t fmts[]     = { 0, 2, 3, 4, 4, 5, 6, 6, 8, 9, 10, 12 };
    static const uint8_t dst_fmts[] = { 4, 5, 6, 12 };
    pixel_engine         pe;
    pixel_reset(&pe);
    uint32_t texel = mem_read16(a->mem, span_rand() & 0xffffe);
    pe.drawctl  = span_rand() & 0xffff;
    pe.src_mode = (span_rand() & 0x1ff80) | ((span_rand() % 5) << 4) | fmts[span_rand() % COUNT(fmts)];
    pe.dst_mode = 12 | (span_rand() & 0x03fffff0);
    /* A fifth blend, two fifths use no output stage, a fifth fog (some also
       blending), and the rest are arbitrary. */
    uint32_t stages = span_rand() % 5;
    if (stages == 0)
        pe.dst_mode = (pe.dst_mode & ~(1U << 18 | 1U << 21 | 1U << 24)) | 1U << 19;
    else if (stages < 3)
        pe.dst_mode &= ~(1U << 19 | 1U << 18 | 1U << 21 | 1U << 24);
    else if (stages == 3)
        pe.dst_mode = (pe.dst_mode & ~(1U << 18 | 1U << 19 | 1U << 24)) | 1U << 21 | (span_rand() & 1U << 19);
    pe.dst_fmt  = dst_fmts[span_rand() % COUNT(dst_fmts)];
    pe.pmask    = span_rand() % 16 ? UINT32_MAX : 0x00ff00ff;
    pe.pat_mode = span_rand() % 16 ? 0 : 0x10000;
    if (op == 0xf0 && span_rand() % 4 == 0) {
        /* The unpadded 565 copy that pixel_copy_565() special-cases. */
        pe.drawctl  = (pe.drawctl & ~15U) | 4;
        pe.src_mode = 0x210 | (span_rand() & SRC_CHROMA) | (span_rand() & 1 ? 4 : 0);
        pe.dst_mode = 0x0050032c | (span_rand() & (1U << 23 | 1U << 25));
        pe.dst_fmt  = 4;
        pe.pmask    = UINT32_MAX;
        pe.pat_mode = 0;
    }
    pe.src_base = span_rand() & 0xfffff;
    pe.dst_base = span_rand() & 0xfffff;
    pe.z_base   = span_rand() & 0xfffff;
    pe.stride   = span_rand() & 0x777777;
    pe.src_mask = span_rand() & 0x07ff07ff;
    pe.scissor_x = (span_rand() % 64) << 16;
    pe.scissor_x |= span_rand() % 400;
    pe.scissor_y = (span_rand() % 64) << 16;
    pe.scissor_y |= span_rand() % 400;
    pe.dither_offset = span_rand();
    pe.fg            = span_rand();
    pe.dst_color     = span_rand();
    pe.fog_color     = span_rand();
    pe.f             = (int32_t) span_rand();
    pe.chroma_color  = span_rand() & 1 ? texel * 0x10001 : span_rand();
    /* Sparse masks make keyed texels common. */
    static const uint32_t key_masks[] = { UINT32_MAX, 0, 0x00010001, 0x00200020, 0x80008000 };
    pe.chroma_mask = span_rand() % 6 ? key_masks[span_rand() % COUNT(key_masks)] : span_rand();
    static const uint32_t thresholds[] = { 0, 254, 255 };
    pe.alpha_thres = span_rand() % 4 ? span_rand() : thresholds[span_rand() % 3];
    pe.x_dir       = span_rand() & 1;
    pe.x_shadow    = (int32_t) ((span_rand() % 320) << 16);
    pe.x           = (int32_t) ((span_rand() % 320) << 16);
    pe.y           = (int32_t) ((span_rand() % 320) << 16);
    pe.z           = (int32_t) span_rand();
    pe.z_ovf       = span_rand() & 1;
    pe.q           = span_rand() % 4 ? span_rand() % (2U << 24) : 0;
    pe.u           = (int32_t) span_rand();
    pe.v           = (int32_t) span_rand();
    pe.u_mask      = pe.src_mask & 0x7ff;
    pe.v_mask      = (pe.src_mask >> 16) & 0x7ff;
    /* Single draws also see an exhausted or negative count. */
    pe.cnt = span_rand() % 8 ? 1 + span_rand() % 24 : (span_rand() & 1 ? 0 : 0xfff0);

    unsigned i2 = (pe.drawctl >> 4) & 31;
    if (i2 > 7 && i2 - 8 >= COUNT(pair2))
        return false;
    first_pair  p1 = pair1[pe.drawctl & 15];
    param_pair  p2 = i2 <= 7 ? pair3[i2] : pair2[i2 - 8];
    param_pair  p3 = pair3[(pe.drawctl >> 9) & 15], p4 = pair3[(pe.drawctl >> 13) & 7];
    pixel_param params[] = { p1.pair.even, p1.pair.odd, p2.even, p2.odd, p3.even, p3.odd, p4.even, p4.odd, P_G, P_B };
    for (unsigned k = 0; k < 10; k++)
        span_param(params[k], &a->core->reg[160 + k], &a->core->reg[176 + k]);
    memcpy(b->core->reg, a->core->reg, sizeof(a->core->reg));
    a->core->pe   = b->core->pe = pe;
    a->core->drew = b->core->drew = false;

    span_key key      = { .src_mode = pe.src_mode & 0x1ffff, .dst_mode = pe.dst_mode & 0x03ff7fff, .dst_fmt = pe.dst_fmt & 15 };
    uint32_t fmt_mask = (pe.dst_fmt & 15) == 12 ? UINT32_MAX : 0xffffU;
    *native           = !pe.pat_mode && (pe.pmask & fmt_mask) == fmt_mask && key_supported(&key);
    return true;
}

static void
span_compare(const fixture *a, const fixture *b, unsigned round, uint8_t op)
{
    const pixel_engine *x = &a->core->pe, *y = &b->core->pe;
    if (memcmp(a->mem.data, b->mem.data, 1 << 20)) {
        for (unsigned i = 0; i < (1u << 20); i++)
            if (a->mem.data[i] != b->mem.data[i]) {
                fprintf(stderr, "round %u op %02x ctl %04x src %05x dst %08x fmt %u: byte %05x %02x != %02x\n",
                        round, op, y->drawctl, y->src_mode, y->dst_mode, y->dst_fmt, i, a->mem.data[i], b->mem.data[i]);
                break;
            }
        abort();
    }
    if (!(x->x_shadow == y->x_shadow && x->x == y->x && x->y == y->y && x->z == y->z && x->z_ovf == y->z_ovf
          && x->u == y->u && x->v == y->v && x->q == y->q && x->u_mask == y->u_mask && x->v_mask == y->v_mask
          && x->r == y->r && x->g == y->g && x->b == y->b && x->a == y->a && x->f == y->f && x->fg == y->fg
          && x->cnt == y->cnt && x->pat_offset == y->pat_offset && x->pick_hit == y->pick_hit
          && a->core->drew == b->core->drew && !memcmp(a->core->reg, b->core->reg, sizeof(a->core->reg)))) {
        fprintf(stderr, "round %u op %02x ctl %04x src %05x dst %08x fmt %u: engine state differs\n",
                round, op, y->drawctl, y->src_mode, y->dst_mode, y->dst_fmt);
        abort();
    }
}

static uint8_t *
span_image(void)
{
    uint8_t *image = malloc(1 << 20);
    assert(image);
    for (unsigned i = 0; i < (1u << 20); i++)
        image[i] = (uint8_t) span_rand();
    return image;
}

/* Native parameter spans match the C path over random render states. */
static void
param_span_matches(void)
{
    uint8_t *image  = span_image();
    unsigned native = 0, rounds = 6000;
    fixture  a = machine(NULL, 0, 0), b = machine(NULL, 0, 0);
    b.core->jit_disabled = true;
    for (unsigned round = 0; round < rounds; round++) {
        memcpy(a.mem.data, image, 1 << 20);
        memcpy(b.mem.data, image, 1 << 20);
        uint8_t op = span_ops[span_rand() % COUNT(span_ops)];
        bool    supported;
        if (!span_state(&a, &b, op, &supported))
            continue;
        native += supported;
        pixel_draw_param(a.core, op, 192, 160, 176, a.mem);
        pixel_draw_param(b.core, op, 192, 160, 176, b.mem);
        span_compare(&a, &b, round, op);
    }
    if (a.core->jit_unavailable)
        native = 0;
    else
        assert(native > rounds / 4);
    done(&a);
    done(&b);
    free(image);
    printf("Vérité native parameter spans matched C in %u supported rounds\n", native);
}

static void
copy_unpadded_565(void)
{
    fixture       f  = machine(NULL, 0, 0);
    pixel_engine *pe = &f.core->pe;
    sixteen_bit(f.core);
    pe->src_mode     = 0x10 | SRC_NO_PAD | SRC_CHROMA;
    pe->dst_mode     = 12 | DST_DITHER | DST_TRANSP_REJECT;
    pe->chroma_color = 0x12341234;
    pe->chroma_mask  = UINT32_MAX;
    pe->drawctl      = 4;
    pe->src_base     = 0x20000;
    pe->src_mask     = 3;
    pe->cnt          = 2;
    f.core->reg[160] = 1 << 16;
    f.core->reg[161] = 5 << 16;
    f.core->reg[176] = 1 << 16;
    f.core->reg[177] = 1 << 16;
    mem_write16(f.mem, pe->src_base + 2, 0x1234);
    mem_write16(f.mem, pe->src_base + 4, 0xdefb);
    mem_write16(f.mem, pe->dst_base + 2, 0xabcd);
    pixel_draw_param(f.core, 0xf0, 160, 160, 176, f.mem);
    assert(mem_read16(f.mem, pe->dst_base + 2) == 0xabcd && !f.core->drew);
    assert(pe->x == 1 << 16 && pe->u == 5 << 16 && pe->u_mask == 3 && pe->cnt == 1);
    pixel_draw_param(f.core, 0xf0, 160, 160, 176, f.mem);
    assert(mem_read16(f.mem, pe->dst_base + 4) == 0xdefb && f.core->drew);
    assert(f.core->reg[160] == 3U << 16 && f.core->reg[161] == 7U << 16 && !pe->cnt);
    done(&f);
}

static void
perspective_division(void)
{
    uint32_t bits = 0x12345678;
    static const int32_t edge[] = { INT32_MIN, INT32_MIN + 1, -1, 0, 1, INT32_MAX - 1, INT32_MAX };
    for (unsigned i = 1; i <= 8192; i++) {
        bits = bits * 1664525U + 1013904223U;
        uint32_t q = i <= 1024 ? i : (bits | 1);
        int32_t u = edge[i % COUNT(edge)];
        int32_t v = (int32_t) bits;
        int32_t ref_u = (int32_t) (((int64_t) u * (INT64_C(1) << 24)) / q);
        int32_t ref_v = (int32_t) (((int64_t) v * (INT64_C(1) << 24)) / q);
        perspective_uv(&u, &v, q);
        assert(u == ref_u && v == ref_v);
    }
}

static void
bilinear_unpadded_565(void)
{
    uint8_t       data[512] = { 0 };
    verite_memory mem = { data, sizeof(data) - 1 };
    pixel_engine  pe;
    pixel_reset(&pe);
    pe.src_base = 508;
    pe.stride   = 4;
    pe.u_mask = pe.v_mask = 1;
    mem_write16(mem, 508, 0xf800);
    mem_write16(mem, 510, 0x07e0);
    mem_write16(mem, 0, 0x001f);
    mem_write16(mem, 2, 0xffff);

    pe.src_mode = 4 | SRC_FILTER | SRC_NO_PAD;
    check_color(sample(&pe, 0x8000, 0x8000, mem), 124, 126, 124, 255);
    check_color(sample(&pe, 0x1c000, -0x8000, mem), 124, 63, 124, 255);
    pe.src_mode |= SRC_U_CLAMP | SRC_V_CLAMP;
    check_color(sample(&pe, 0x1c000, -0x8000, mem), 0, 252, 0, 255);
}

static void
packed_yuv_clamp(void)
{
    uint8_t       data[8] = { 0 };
    verite_memory mem     = { data, sizeof(data) - 1 };
    pixel_engine  pe;
    pixel_reset(&pe);
    pe.src_mode = 13 | SRC_U_CLAMP;
    pe.u_mask   = 0;
    mem_write32(mem, 0, 0x1280f280);
    check_color(sample(&pe, 0x10000, 0, mem), 128, 18, 128, 255);
    pe.src_mode |= SRC_FILTER;
    check_color(sample(&pe, -0x8000, 0, mem), 128, 18, 128, 255);
    check_color(sample(&pe, 0x18000, 0, mem), 128, 129, 128, 255);
}

static void
bilinear_matches_nearest_taps(void)
{
    uint8_t data[512];
    uint32_t bits = 1;
    for (unsigned i = 0; i < COUNT(data); i++) {
        bits    = bits * 1664525U + 1013904223U;
        data[i] = bits >> 24;
    }
    verite_memory mem = { data, sizeof(data) - 1 };
    pixel_engine pe;
    pixel_reset(&pe);
    pe.src_base = sizeof(data) - 4;
    pe.stride   = 0x14;
    pe.u_mask = pe.v_mask = 3;
    pe.chroma_mask = 0xff;

    static const unsigned modes[] = { 0, 2, 4, 4 | SRC_NO_PAD, 4 | SRC_BGR,
                                      4 | SRC_CHROMA, 2 | SRC_CHROMA, 5, 8, 13 };
    static const int32_t coords[] = { -0x18000, -0x100, 0, 0x7000, 0x1ff00, 0x3e000, 0x51000 };
    for (unsigned mode = 0; mode < COUNT(modes); mode++) {
        for (unsigned edge = 0; edge < 4; edge++) {
            pe.src_mode = modes[mode] | ((edge & 1) ? SRC_U_CLAMP : 0) | ((edge & 2) ? SRC_V_CLAMP : 0);
            for (unsigned y = 0; y < COUNT(coords); y++) {
                for (unsigned x = 0; x < COUNT(coords); x++) {
                    int32_t u = coords[x], v = coords[y];
                    int32_t adjusted = (modes[mode] == 13 && (edge & 1) && u > 0) ? u - 1 : u;
                    int32_t fu = (adjusted >> 8) & 255, fv = (v >> 8) & 255;
                    int32_t u0 = (u >> 16) * 65536, v0 = (v >> 16) * 65536;
                    if (modes[mode] == 13 && (edge & 1))
                        u0 = (adjusted >> 16) * 65536 + 1;
                    color taps[] = { sample(&pe, u0, v0, mem), sample(&pe, u0 + 65536, v0, mem),
                                     sample(&pe, u0, v0 + 65536, mem), sample(&pe, u0 + 65536, v0 + 65536, mem) };
                    pe.src_mode |= SRC_FILTER;
                    color filtered = sample(&pe, u, v, mem);
                    pe.src_mode &= ~SRC_FILTER;
                    for (unsigned k = 0; k < 4; k++) {
                        int32_t top = taps[0].channel[k] * (256 - fu) + taps[1].channel[k] * fu;
                        int32_t bot = taps[2].channel[k] * (256 - fu) + taps[3].channel[k] * fu;
                        top = (top + 128) / 256;
                        bot = (bot + 128) / 256;
                        assert(filtered.channel[k] == (top * (256 - fv) + bot * fv + 128) / 256);
                    }
                }
            }
        }
    }
}

#ifdef VERITE_JIT
static void
jit_option(void)
{
    static const uint32_t program[] = {
        IMM(0x76, 128, 40), INS(0x00, 128, 128, 2), HALT
    };
    fixture f = machine(program, COUNT(program), 0);
    assert(!f.core->jit_disabled);
    verite_core_set_jit(f.core, 0);
    run_core(&f);
    assert(f.core->halted && f.core->reg[128] == 42);
    assert(!f.core->jit && !f.core->jit_unavailable);
    verite_core_reset(f.core);
    assert(f.core->jit_disabled);
    done(&f);
}

static unsigned
jit_compare(fixture *native, fixture *reference, unsigned budget)
{
    verite_core *a = native->core;
    verite_core *b = reference->core;
    unsigned cycles = risc_jit_run(a, native->mem, budget);
    for (unsigned used = 0; used < cycles;) {
        assert(risc_step(b, false, 0, reference->mem, (verite_bus) { &board, reference }));
        used += 1 + b->dram_wait;
        assert(used <= cycles);
    }
    assert(a->pc == b->pc && a->npc == b->npc && a->timer == b->timer);
    assert(a->dram_row == b->dram_row && a->dram_wait == b->dram_wait);
    assert(a->clip == b->clip && a->drew == b->drew && a->stalled == b->stalled);
    assert(!memcmp(a->reg, b->reg, sizeof(a->reg)));
    assert(!memcmp(native->mem.data, reference->mem.data, native->mem.mask + 1));
    assert(a->seed == b->seed && a->scale == b->scale && a->seed_index == b->seed_index);
    const pixel_engine *p = &a->pe, *q = &b->pe;
    assert(p->x_shadow == q->x_shadow && p->x_dir == q->x_dir && p->x == q->x && p->y == q->y);
    assert(p->z == q->z && p->z_ovf == q->z_ovf && p->q == q->q && p->cnt == q->cnt);
    assert(p->u == q->u && p->v == q->v && p->u_dir == q->u_dir && p->v_dir == q->v_dir);
    assert(p->u_mask == q->u_mask && p->v_mask == q->v_mask && p->fg == q->fg);
    assert(p->r == q->r && p->g == q->g && p->b == q->b && p->a == q->a && p->f == q->f);
    assert(p->pick_hit == q->pick_hit);
    return cycles;
}

/* Run both cores to end_pc, using native blocks where the JIT takes them. */
static unsigned
jit_follow(fixture *native, fixture *reference, uint32_t end_pc)
{
    unsigned native_cycles = 0;
    while (native->core->pc != end_pc) {
        unsigned cycles = jit_compare(native, reference, 64);
        if (cycles) {
            native_cycles += cycles;
            continue;
        }
        assert(risc_step(native->core, false, 0, native->mem, (verite_bus) { &board, native }));
        assert(risc_step(reference->core, false, 0, reference->mem, (verite_bus) { &board, reference }));
    }
    jit_compare(native, reference, 0);
    return native_cycles;
}

static void
jit_program(fixture *a, fixture *b, const uint32_t *words, size_t count)
{
    a->core->pc = b->core->pc = 0;
    a->core->npc = b->core->npc = 4;
    for (size_t i = 0; i < count; i++) {
        mem_write32(a->mem, i * 4, words[i]);
        mem_write32(b->mem, i * 4, words[i]);
    }
}

static void
jit_differential(void)
{
    static const uint32_t loop[] = {
        INS(0x01, 128, 128, 1),
        INS(0x61, 0xff, 0xfe, 128),          /* bnez r128, entry */
        INS(0x00, 129, 129, 7),              /* delay slot */
        HALT
    };
    fixture a = machine(loop, COUNT(loop), 0);
    fixture b = machine(loop, COUNT(loop), 0);
    a.core->reg[128] = b.core->reg[128] = 7;
    a.core->timer = b.core->timer = UINT32_MAX - 9;
    unsigned cycles = jit_compare(&a, &b, 11);
    if (a.core->jit_unavailable) {
        done(&a);
        done(&b);
        return;
    }
    assert(cycles == 9 && a.core->pc == 0);
    assert(jit_compare(&a, &b, 40) == 12 && a.core->pc == 12);
    assert(a.core->reg[129] == 49);

    /* Recompile the same PC after VRAM changes. Cover all native arithmetic
       forms, including segmented aliasing and signed multiply edge cases. */
    static const uint8_t ops[] = {
        0x40, 0x41, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x4b, 0x4c, 0x4d,
        0x52, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x5c, 0x5d, 0x5e,
        0x76, 0x77
    };
    static const uint8_t fields[] = { 0, 3, 13, 16, 64, 65, 87, 112, 128, 129, 164, 231, 255 };
    uint32_t value = 0x12345678;
    for (unsigned round = 0; round < 12; round++) {
        uint32_t code[33];
        for (unsigned r = 128; r < 256; r++) {
            value = value * 1664525U + 1013904223U;
            a.core->reg[r] = b.core->reg[r] = value;
        }
        a.core->seg = b.core->seg = round * 0x463U;
        unsigned n = COUNT(fields);
        for (unsigned i = 0; i < 32; i++) {
            unsigned op = round < 8 ? ((round & 3) << 4) | (i % 15)
                                    : ops[i % COUNT(ops)];
            if ((op & 15) == 15)
                op--;
            value = value * 1664525U + 1013904223U;
            unsigned s1 = (op < 0x10 || (op >= 0x40 && op < 0x50)) ? (uint8_t) value : fields[(value >> 24) % n];
            code[i] = INS(op, fields[((value >> 8) + i) % n], fields[(value >> 16) % n], s1);
        }
        code[32] = HALT;
        jit_program(&a, &b, code, 33);
        a.core->slow_precharge = b.core->slow_precharge = round == 0;
        assert(jit_compare(&a, &b, 40) == (round == 0 ? 33 : 32));
    }

    static const uint32_t memory[] = {
        INS(0x70, 129, 0, 128), INS(0x71, 130, 0, 128), INS(0x72, 131, 0, 128),
        INS(0x78, 1, 131, 128), 0, INS(0x79, 2, 131, 128),
        0, INS(0x7a, 8, 132, 128), HALT,
        INS(0x74, 135, 1, 128), INS(0x7c, 16, 135, 128), HALT
    };
    jit_program(&a, &b, memory, COUNT(memory));
    a.core->reg[128] = b.core->reg[128] = 0;
    a.core->reg[132] = b.core->reg[132] = IMM(0x76, 140, 0xface);
    assert(jit_compare(&a, &b, 16) == 4);
    assert(jit_compare(&a, &b, 16) == 4);
    assert(mem_read32(a.mem, 32) == a.core->reg[132]);
    assert(jit_compare(&a, &b, 16) == 3);
    assert(a.core->reg[140] == 0xface);

    static const uint32_t side_exit[] = {
        IMM(0x76, 140, 0x1234),
        INS(0x72, 131, 0, 128),
        IMM(0x76, 140, 0xffff),
        HALT
    };
    jit_program(&a, &b, side_exit, COUNT(side_exit));
    a.core->reg[128] = b.core->reg[128] = 0xffe00400;
    assert(jit_compare(&a, &b, 5) == 1);
    assert(a.core->pc == 4 && a.core->reg[140] == 0x1234);
    assert(jit_compare(&a, &b, 5) == 0);
    done(&a);
    done(&b);
    puts("Vérité " JIT_NAME " JIT differential cases passed");
}

/* The native perspective division gives the exact truncating quotient,
   including where the double-precision estimate needs its correction. */
static void
jit_perspective_division(void)
{
#    ifdef VERITE_JIT_ARM64
    uint8_t *code = a64_alloc_code(4096);
    assert(code);
    as  emitter = { code };
    as *a       = &emitter;
    /* void fn(pixel_engine *pe, int32_t uv[2]) */
    a64_write_begin();
    a64_mov(a, true, PE, 0);
    LD(UR, 1, 0);
    LD(VR, 1, 4);
    emit_divide_uv(a);
    ST(UR, 1, 0);
    ST(VR, 1, 4);
    a64_ret(a);
    a64_write_end(code, a->p - code);
#    else
    uint8_t *code = alloc_code();
    assert(code);
    /* The divide reads 2^24 from the span constants before the code. */
    span_consts *consts = (span_consts *) code;
    consts->two24       = 16777216.0;
    code += sizeof(span_consts);
    as a = { code };
    /* void fn(pixel_engine *pe, int32_t uv[2]) */
#    ifdef _WIN32
    unsigned arg_pe = RCX, arg_uv = RDX;
#    else
    unsigned arg_pe = RDI, arg_uv = RSI;
#    endif
    b8(&a, 0x41), b8(&a, 0x54); /* push r12 */
    rr(&a, 0x89, arg_pe, PE, true);
    rr(&a, 0x89, arg_uv, R9, true);
    rm(&a, 0x8b, R10, R9, NO_INDEX, 0, false, false);
    rm(&a, 0x8b, R11, R9, NO_INDEX, 4, false, false);
    emit_divide_uv(&a, consts);
    rm(&a, 0x89, R10, R9, NO_INDEX, 0, false, false);
    rm(&a, 0x89, R11, R9, NO_INDEX, 4, false, false);
    b8(&a, 0x41), b8(&a, 0x5c); /* pop r12 */
    b8(&a, 0xc3);
#    endif
    void (*divide)(pixel_engine *, int32_t *) = (void (*)(pixel_engine *, int32_t *)) (void *) code;

    static const int32_t edge[] = { INT32_MIN, INT32_MIN + 1, -(1 << 24), -1, 0, 1, 1 << 24, INT32_MAX - 1, INT32_MAX };
    pixel_engine pe;
    pixel_reset(&pe);
    uint32_t bits = 0x2468ace1;
    for (unsigned i = 0; i < 400000; i++) {
        bits = bits * 1664525U + 1013904223U;
        uint32_t q = i < 4096 ? i : (bits >> (i % 24)) | (i & 1);
        int32_t  u = edge[i % COUNT(edge)];
        bits = bits * 1664525U + 1013904223U;
        int32_t v = (int32_t) bits;
        if (q && i % 3 == 0) {
            /* A multiple of q, or one either side, where rounding matters. */
            int64_t k = (int64_t) (int32_t) bits % (INT64_C(1) << 20);
            int64_t n = (k * q) >> 24;
            v = (int32_t) (n + (int64_t) (i % 5) - 2);
        }
        int32_t uv[2] = { u, v };
        pe.q = q;
        divide(&pe, uv);
        int32_t ref_u = q ? (int32_t) (((int64_t) u * (INT64_C(1) << 24)) / q) : u;
        int32_t ref_v = q ? (int32_t) (((int64_t) v * (INT64_C(1) << 24)) / q) : v;
        if (uv[0] != ref_u || uv[1] != ref_v) {
            fprintf(stderr, "q %u: %d, %d -> %d, %d; expected %d, %d\n", q, u, v, uv[0], uv[1], ref_u, ref_v);
            abort();
        }
    }
    puts("Vérité " JIT_NAME " JIT perspective division cases passed");
}

static void
jit_pixel_ops(void)
{
    fixture a = machine(NULL, 0, 0);
    fixture b = machine(NULL, 0, 0);

    /* Every parameter step form, with both U/V orders, Z scissoring, zero and
       non-zero Q seeds, segmented operands, and constant registers. */
    static const uint8_t fields[] = { 0, 1, 3, 16, 17, 64, 65, 87, 112, 128, 129, 164, 231, 255 };
    static const uint32_t modes[] = { 0, SRC_SWAP_UV, SRC_Z_SCISSOR, SRC_SWAP_UV | SRC_Z_SCISSOR };
    uint32_t value = 0xdeadbeef;
    unsigned native = 0;
    for (unsigned round = 0; round < 64; round++) {
        uint32_t code[33];
        for (unsigned r = 128; r < 256; r++) {
            value = value * 1664525U + 1013904223U;
            /* Keep some values zero, negative, and beyond the 8-bit channels. */
            uint32_t v = (r & 7) == 0 ? 0 : (r & 7) == 1 ? value | 0x80000000U : value;
            a.core->reg[r] = b.core->reg[r] = v;
        }
        a.core->seg = b.core->seg = round * 0x463U;
        a.core->pe.src_mode = b.core->pe.src_mode = modes[round & 3];
        a.core->pe.src_mask = b.core->pe.src_mask = value;
        for (unsigned i = 0; i < 32; i++) {
            value = value * 1664525U + 1013904223U;
            unsigned n = COUNT(fields);
            code[i]    = INS(0xd0 + ((i + round) & 15), fields[((value >> 8) + i) % n],
                             fields[(value >> 16) % n], fields[(value >> 24) % n]);
        }
        code[32] = HALT;
        jit_program(&a, &b, code, 33);
        native += jit_follow(&a, &b, 32 * 4);
    }
    if (a.core->jit_unavailable) {
        done(&a);
        done(&b);
        return;
    }
    assert(native >= 64 * 16);

    /* A step-built parallel fill, as in parallel_fill(), runs as one block. */
    static const uint32_t fill[] = {
        IMM(0x77, 128, 3), IMM(0x77, 129, 2), INS(0xd8, 140, 128, 0),
        IMM(0x77, 130, 5), INS(0xd7, 142, 130, 0), INS(0xe1, 144, 146, 148), HALT
    };
    pixel_reset(&a.core->pe);
    pixel_reset(&b.core->pe);
    sixteen_bit(a.core);
    sixteen_bit(b.core);
    a.core->pe.fg = b.core->pe.fg = 0xf800f800;
    a.core->drew = b.core->drew = false;
    jit_program(&a, &b, fill, COUNT(fill));
    assert(jit_compare(&a, &b, 64) == 6);
    assert(a.core->pc == 24 && a.core->drew && mem_read16(a.mem, 0x10806) == 0xf800);

    /* Parameter draws, one in a branch delay slot. */
    static const uint32_t param[] = {
        IMM(0x76, 200, 1), INS(0xf3, 192, 160, 176),
        IMM(0x76, 201, 1), 0x68000002, INS(0xf0, 192, 160, 176), HALT, HALT
    };
    for (fixture *f = &a; f; f = f == &a ? &b : NULL) {
        pixel_reset(&f->core->pe);
        sixteen_bit(f->core);
        f->core->pe.dst_fmt = 0xc;
        f->core->pe.stride  = 0x0400;
        f->core->pe.drawctl = 6;
    }
    a.core->pe.cnt = b.core->pe.cnt = 3;
    for (unsigned r = 160; r < 192; r++)
        a.core->reg[r] = b.core->reg[r] = 0;
    a.core->reg[193] = b.core->reg[193] = 0;
    a.core->reg[161] = b.core->reg[161] = 10 << 16;
    a.core->reg[176] = b.core->reg[176] = 1 << 16;
    a.core->reg[177] = b.core->reg[177] = 20 << 16;
    jit_program(&a, &b, param, COUNT(param));
    assert(jit_compare(&a, &b, 64) == 5);
    assert(mem_read32(a.mem, 0x10008) == 0xff320000 && !a.core->pe.cnt);
    assert(a.core->pc == 24 && a.core->reg[193] == (70U << 16));

    /* Draws from the input FIFO stay in the interpreter. */
    static const uint32_t fifo[] = { IMM(0x76, 200, 1), INS(0xf0, 192, 32, 32), HALT };
    jit_program(&a, &b, fifo, COUNT(fifo));
    assert(jit_compare(&a, &b, 64) == 0);
    done(&a);
    done(&b);
    puts("Vérité " JIT_NAME " JIT pixel-engine cases passed");
}

/* Run both cores for at most steps blocks or instructions, stopping at end_pc. */
static void
jit_follow_bounded(fixture *native, fixture *reference, uint32_t end_pc, unsigned steps)
{
    while (steps-- && native->core->pc != end_pc) {
        if (jit_compare(native, reference, 64))
            continue;
        bool a = risc_step(native->core, false, 0, native->mem, (verite_bus) { &board, native });
        bool b = risc_step(reference->core, false, 0, reference->mem, (verite_bus) { &board, reference });
        assert(a == b);
        if (!a)
            break;
        jit_compare(native, reference, 0);
    }
}

/* Draw sites in RISC blocks: spans found through the site cache, the C
   fallback, single-draw write-back, copies into the block's own code, and
   loops that draw. */
static void
jit_draw_sites(void)
{
    uint8_t *image = span_image();
    fixture  a = machine(NULL, 0, 0), b = machine(NULL, 0, 0);
    b.core->jit_disabled = true;
    unsigned native = 0;
    for (unsigned round = 0; round < 3000; round++) {
        memcpy(a.mem.data, image, 1 << 20);
        memcpy(b.mem.data, image, 1 << 20);
        uint8_t op = span_ops[span_rand() % COUNT(span_ops)];
        bool    supported;
        if (!span_state(&a, &b, op, &supported))
            continue;
        /* Mostly direct registers, sometimes a discarding or segmented destination. */
        unsigned d = span_rand() % 4 ? 192 : span_rand() & 1 ? 0 : 96;
        const uint32_t program[] = { IMM(0x76, 200, 1), INS(op, d, 160, 176), IMM(0x76, 201, 2), HALT };
        jit_program(&a, &b, program, COUNT(program));
        a.core->seg = b.core->seg = span_rand();
        /* Run twice so the second pass finds the span through the site. */
        for (unsigned pass = 0; pass < 2; pass++) {
            if (pass) {
                memcpy(a.mem.data, b.mem.data, 1 << 20);
                jit_program(&a, &b, program, COUNT(program));
            }
            jit_follow_bounded(&a, &b, 12, 6);
            span_compare(&a, &b, round, op);
        }
        native += supported;
        if (a.core->jit_unavailable)
            break;
    }
    if (a.core->jit_unavailable) {
        done(&a);
        done(&b);
        free(image);
        return;
    }
    assert(native > 500);

    /* A supported single draw continues the block and writes back. */
    static const uint32_t flat[] = {
        IMM(0x76, 200, 1), INS(0xd7, 142, 130, 0), INS(0xf0, 196, 160, 176), IMM(0x76, 201, 2), HALT
    };
    for (fixture *f = &a; f; f = f == &a ? &b : NULL) {
        memset(f->mem.data, 0, 1 << 20);
        pixel_reset(&f->core->pe);
        sixteen_bit(f->core);
        f->core->pe.drawctl  = 2;
        f->core->pe.dst_mode = 12 | (1U << 20);
        f->core->pe.fg       = 0xff336699;
        f->core->reg[130]    = 1 << 16;
        f->core->reg[160]    = 5 << 16;
        f->core->reg[161]    = 7 << 16;
        f->core->reg[176]    = 1 << 16;
        f->core->reg[177]    = 0;
    }
    jit_program(&a, &b, flat, COUNT(flat));
    assert(jit_compare(&a, &b, 64) == 4);
    assert(a.core->pc == 16 && a.core->reg[196] == 6U << 16 && a.core->drew && !a.core->pe.cnt);

    /* The same draw into the block's own code leaves right after it. */
    for (fixture *f = &a; f; f = f == &a ? &b : NULL) {
        f->core->pe.dst_base = 0;
        f->core->pe.stride   = 0;
        f->core->reg[160]    = 6 << 16;
        f->core->reg[161]    = 0;
    }
    jit_program(&a, &b, flat, COUNT(flat));
    assert(jit_compare(&a, &b, 64) == 3 && a.core->pc == 12);

    /* A loop of single draws stays native and leaves when the count runs out. */
    static const uint32_t loop[] = {
        INS(0xd7, 142, 130, 0),
        INS(0xf0, 160, 160, 176),
        INS(0x01, 128, 128, 1),
        INS(0x61, 0xff, 0xfc, 128), /* bnez r128, 0 */
        IMM(0x76, 129, 0),
        HALT
    };
    for (fixture *f = &a; f; f = f == &a ? &b : NULL) {
        f->core->pe.dst_base = 0x10000;
        f->core->pe.stride   = 0x0300;
        f->core->reg[128]    = 9;
        f->core->reg[160]    = 2 << 16;
        f->core->reg[161]    = 3 << 16;
        f->core->timer       = 100;
    }
    jit_program(&a, &b, loop, COUNT(loop));
    assert(jit_compare(&a, &b, 200) == 45 && a.core->pc == 20);
    for (unsigned x = 2; x < 11; x++)
        assert(mem_read16(a.mem, 0x10000 + 3 * 1024 + 2 * x));

    /* At 0x100, the second draw lands in the words after this block, which it
       guards up to 0x17f, so the loop leaves in its second iteration. */
    static const uint32_t walk[] = {
        INS(0xd7, 142, 130, 0),
        INS(0xf0, 160, 160, 176),
        INS(0x01, 128, 128, 1),
        INS(0x61, 0xff, 0xfc, 128), /* bnez r128, 0x100 */
        IMM(0x76, 129, 0),
        HALT
    };
    for (fixture *f = &a; f; f = f == &a ? &b : NULL) {
        for (size_t i = 0; i < COUNT(walk); i++)
            mem_write32(f->mem, 0x100 + 4 * (uint32_t) i, walk[i]);
        f->core->pc          = 0x100;
        f->core->npc         = 0x104;
        f->core->pe.dst_base = 0;
        f->core->pe.stride   = 0;
        f->core->reg[128]    = 9;
        f->core->reg[160]    = 0xc0 << 16;
        f->core->reg[161]    = 0;
        f->core->reg[176]    = (uint32_t) -(1 << 16);
    }
    assert(jit_compare(&a, &b, 200) == 7 && a.core->pc == 0x108);

    /* Sites rebuild after the span cache drops its code. */
    risc_jit_reset_sites(a.core);
    jit_program(&a, &b, flat, COUNT(flat));
    a.core->pe.dst_base = b.core->pe.dst_base = 0x10000;
    a.core->pe.cnt = b.core->pe.cnt = 1;
    a.core->reg[160] = b.core->reg[160] = 40 << 16;
    assert(jit_compare(&a, &b, 64) == 4);

    done(&a);
    done(&b);
    free(image);
    printf("Vérité draw sites matched the interpreter in %u supported rounds\n", native);
}

static void
jit_extra_features(void)
{
    /* 1. Native loop with memory load and non-self-modifying store. */
    static const uint32_t mem_loop[] = {
        INS(0x72, 130, 0, 128),              /* lw r130, [r128] */
        INS(0x00, 130, 130, 1),              /* add r130, r130, 1 */
        INS(0x7a, 0, 130, 129),              /* sw [r129], r130 */
        INS(0x00, 128, 128, 4),              /* add r128, r128, 4 */
        INS(0x01, 131, 131, 1),              /* r131-- */
        INS(0x61, 0xff, 0xfa, 131),          /* bnez r131, 0 */
        INS(0x00, 129, 129, 4),              /* delay slot: r129 += 4 */
        HALT
    };
    fixture a = machine(mem_loop, COUNT(mem_loop), 0);
    fixture b = machine(mem_loop, COUNT(mem_loop), 0);
    for (unsigned i = 0; i < 4; i++) {
        mem_write32(a.mem, 0x2000 + 4 * i, 10 + i);
        mem_write32(b.mem, 0x2000 + 4 * i, 10 + i);
    }
    a.core->reg[128] = b.core->reg[128] = 0x2000;
    a.core->reg[129] = b.core->reg[129] = 0x3000;
    a.core->reg[131] = b.core->reg[131] = 4;
    if (!a.core->jit_unavailable) {
        assert(jit_compare(&a, &b, 100) == 28);
        assert(a.core->pc == 28 && mem_read32(a.mem, 0x3000) == 11 && mem_read32(a.mem, 0x300c) == 14);
    }

    /* 2. Delay-slot memory ops (local hit + MMIO side-exit). */
    static const uint32_t delay_mem[] = {
        0x68000002,              /* b +8 -> pc 12 */
        INS(0x72, 130, 0, 128),  /* delay slot: lw r130, [r128] */
        HALT,
        HALT
    };
    jit_program(&a, &b, delay_mem, COUNT(delay_mem));
    a.core->reg[128] = b.core->reg[128] = 0x2000;
    assert(jit_compare(&a, &b, 16) == 2 && a.core->reg[130] == 10 && a.core->pc == 12);

    jit_program(&a, &b, delay_mem, COUNT(delay_mem));
    a.core->reg[128] = b.core->reg[128] = 0xffe00400;
    assert(jit_compare(&a, &b, 16) == 1 && a.core->pc == 4 && a.core->npc == 12);

    /* 3. 0xc0..0xc3, 0xc4, 0x0f/0x1f, 0x42/0x53, 0x4e/0x4f/0x5f, special regs, FIFO pops. */
    static const uint32_t ops_prog[] = {
        IMM(0x76, 128, 0x5678),
        IMM(0x77, 128, 0x1234),
        INS(0xc2, 130, 0, 128),
        INS(0xc3, 132, 0, 128),
        IMM(0x77, 134, 0x4000),  /* 2.0f */
        INS(0x0f, 135, 134, 4),  /* f2i(2.0f, 4) = 32 */
        IMM(0x76, 136, 4),
        INS(0x42, 137, 136, 2),  /* seed_op */
        INS(0x53, 138, 136, 136),
        INS(0x4e, 0, 0x12, 0x04), /* pixel_spr dst_base = 0x1200? imm16 */
        INS(0x4f, 0, 136, 0x05),  /* pixel_spr dst_mode = r136 */
        INS(0x10, 139, 0, 34),    /* read SEED */
        INS(0x10, 140, 0, 35),    /* read SEG */
        INS(0x10, 141, 0, 36),    /* read SCALE */
        INS(0x10, 142, 0, 37),    /* read FLAG */
        INS(0x10, 143, 0, 32),    /* pop SWFIFO */
        INS(0x10, 144, 0, 33),    /* pop FIFO */
        INS(0xc4, 146, 147, 148), /* sort_segments */
        HALT
    };
    jit_program(&a, &b, ops_prog, COUNT(ops_prog));
    a.core->reg[146] = b.core->reg[146] = 30;
    a.core->reg[147] = b.core->reg[147] = 10;
    a.core->reg[148] = b.core->reg[148] = 20;
    write_io(&a, VIO_FIFO, 4, 0x11223344);
    write_io(&a, VIO_FIFO, 4, 0x55667788);
    write_io(&b, VIO_FIFO, 4, 0x11223344);
    write_io(&b, VIO_FIFO, 4, 0x55667788);
    assert(jit_compare(&a, &b, 64) == 18);
    assert(a.core->reg[135] == 32 && a.core->reg[143] == 0x44332211 && a.core->reg[144] == 0x55667788);

    /* 4. slow_precharge with same-row and cross-row loads/stores. */
    static const uint32_t slow_prog[] = {
        INS(0x72, 130, 0, 128), /* lw r130, [0x2000] (row 2 != row 0) */
        INS(0x72, 131, 0, 129), /* lw r131, [0x2004] (row 2 == row 2) */
        INS(0x7a, 0, 130, 128), /* sw [0x2000], r130 */
        HALT
    };
    jit_program(&a, &b, slow_prog, COUNT(slow_prog));
    a.core->slow_precharge = b.core->slow_precharge = true;
    a.core->dram_row       = b.core->dram_row       = 5;
    a.core->reg[128]       = b.core->reg[128]       = 0x2000;
    a.core->reg[129]       = b.core->reg[129]       = 0x2004;
    jit_compare(&a, &b, 64);

    /* 5. page_tracking + risc_jit_run_chain. */
    a.core->slow_precharge = b.core->slow_precharge = false;
    atomic_uchar *dirty = verite_core_enable_page_tracking(a.core);
    assert(dirty != NULL);
    static const uint32_t chain_prog[] = {
        IMM(0x76, 128, 1),
        0x68000001,
        IMM(0x76, 129, 2),
        IMM(0x76, 130, 3),
        IMM(0x76, 131, 4),
        HALT
    };
    jit_program(&a, &b, chain_prog, COUNT(chain_prog));
    unsigned chained = risc_jit_run_chain(a.core, a.mem, 64);
    assert(chained == 5 && a.core->reg[128] == 1 && a.core->reg[129] == 2 && a.core->reg[130] == 3
           && a.core->reg[131] == 4);
    b.core->timer = a.core->timer;
    memcpy(b.core->reg, a.core->reg, sizeof(a.core->reg));

    /* 6. Loop with delay-slot MMIO side-exit (iteration 0 and iteration 1). */
    static const uint32_t loop_delay_exit[] = {
        INS(0x01, 131, 131, 1),    /* r131-- */
        INS(0x61, 0xff, 0xfe, 131),/* bnez r131, 0 */
        INS(0x72, 130, 0, 128),    /* delay slot: lw r130, [r128] */
        HALT
    };
    jit_program(&a, &b, loop_delay_exit, COUNT(loop_delay_exit));
    a.core->reg[128] = b.core->reg[128] = 0xffe00400;
    a.core->reg[131] = b.core->reg[131] = 2;
    assert(jit_compare(&a, &b, 64) == 2 && a.core->pc == 8 && a.core->npc == 0);

    jit_program(&a, &b, loop_delay_exit, COUNT(loop_delay_exit));
    a.core->reg[128] = b.core->reg[128] = 0x2000;
    a.core->reg[131] = b.core->reg[131] = 2;
    assert(jit_compare(&a, &b, 64) == 6 && a.core->pc == 12);

    /* 7. Z-buffered span dirties color and Z pages separately without bumping global_gen. */
    pixel_reset(&a.core->pe);
    sixteen_bit(a.core);
    a.core->pe.dst_base = 0x10000;
    a.core->pe.z_base   = 0x80000;
    a.core->pe.stride   = 0x04040400;
    a.core->pe.drawctl  = 2;
    a.core->pe.dst_mode = 12 | DST_ZBUF_WRITE;
    a.core->pe.cnt      = 4;
    a.core->reg[160]    = 1 << 16;
    a.core->reg[161]    = 0;
    a.core->reg[176]    = 1 << 16;
    a.core->reg[177]    = 0;
    static const uint32_t zspan_prog[] = {
        INS(0xf3, 192, 160, 176),
        HALT
    };
    jit_program(&a, &b, zspan_prog, COUNT(zspan_prog));
    uint32_t ggen0 = a.core->global_gen;
    uint32_t cgen0 = a.core->page_gen[0x10000 >> 12];
    uint32_t zgen0 = a.core->page_gen[0x80000 >> 12];
    pixel_draw_param(a.core, 0xf3, 192, 160, 176, a.mem);
    assert(a.core->global_gen == ggen0);
    assert(a.core->page_gen[0x10000 >> 12] == cgen0 + 1);
    assert(a.core->page_gen[0x80000 >> 12] == zgen0 + 1);

    done(&a);
    done(&b);
    puts("Vérité " JIT_NAME " extra JIT cases passed");
}
#endif

int
main(void)
{
    dram_precharge_and_refresh();
    alu_and_delay_slots();
    vector_register_pairs();
    link_addresses();
    memory_byte_order();
    fifo_stall();
    host_forced_instructions();
    reciprocal_seed();
    dma_list();
    parallel_fill();
    parallel_xor_blit();
    parameter_iteration();
    five_pair_alignment();
    draw_fifo_order();
    texture_masks();
    perspective_uses_previous_q();
    perspective_span_swapped_uv();
    perspective_division();
    palette_loader();
    absolute_jumps();
    float_conversion();
    signed_products();
    raster_ops();
    pixel_formats();
    dither_before_quantizing();
    copy_unpadded_565();
    parallel_copy_matches();
    parallel_copy_word_paths();
    param_span_matches();
    bilinear_unpadded_565();
    packed_yuv_clamp();
    bilinear_matches_nearest_taps();
    puts("Vérité regression cases passed");
#ifdef VERITE_JIT
    jit_option();
    jit_differential();
    jit_perspective_division();
    jit_pixel_ops();
    jit_draw_sites();
    jit_extra_features();
#endif
    return 0;
}
