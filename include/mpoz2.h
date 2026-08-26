/* mpoz2.h -- umbrella header for the mpoz2 library.
 *
 * mpoz2 (Multiple Precision Ozaki scheme II) exposes its API with the
 * historical `oz2_` prefix.  This header simply forwards to oz2.h so that
 * either spelling works:
 *
 *     #include <mpoz2.h>      // or
 *     #include <oz2.h>
 *
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 */
#ifndef MPOZ2_UMBRELLA_H
#define MPOZ2_UMBRELLA_H
#include "oz2.h"
#endif /* MPOZ2_UMBRELLA_H */
