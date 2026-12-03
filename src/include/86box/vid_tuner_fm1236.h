/*
 * 86Box    A hypervisor and IBM PC system emulator that specializes in
 *          running old operating systems and software designed for IBM
 *          PC systems and compatibles from 1981 through fairly recent
 *          system designs based on the PCI bus.
 *
 *          This file is part of the 86Box distribution.
 *
 *          Definitions for the Philips FM1236 TV/FM tuner module.
 *
 * Authors: Cacodemon345
 *
 *          Copyright 2026 Cacodemon345.
 */
#ifndef EMU_VID_TUNER_FM1236_H
#define EMU_VID_TUNER_FM1236_H

/* 7-bit I2C addresses selectable through the AS pin (datasheet p. 13). */
#define FM1236_I2C_ADDR_C0 0x60
#define FM1236_I2C_ADDR_C2 0x61 /* AS pin floating */
#define FM1236_I2C_ADDR_C4 0x62
#define FM1236_I2C_ADDR_C6 0x63

extern void *fm1236_init(void *i2c, uint8_t addr);
extern void  fm1236_close(void *priv);

#endif /*EMU_VID_TUNER_FM1236_H*/
