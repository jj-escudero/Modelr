#ifndef CSHAPEGEOMETRY_H
#define CSHAPEGEOMETRY_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* STEP6F conservative pairing. Packed float 3-vectors, triangle triples,
 * optional UV (two floats per ordered triangle corner). No input is changed.
 * paired_face[f] is UINT32_MAX or the reciprocal partner. quad_vertices stores
 * four ordered point indices for the lower-numbered face in a pair, with the
 * original diagonal at corners 0 and 2. Capacity: face_count, face_count*4.
 * Returns 0 on success, 1 for invalid input / allocation failure. */
int32_t modelr_group_quads(const float *positions, const float *normals,
                          uint32_t vertex_count, const uint32_t *faces,
                          uint32_t face_count, const float *corner_uv,
                          uint32_t *paired_face, uint32_t *quad_vertices);
#ifdef __cplusplus
}
#endif
#endif
