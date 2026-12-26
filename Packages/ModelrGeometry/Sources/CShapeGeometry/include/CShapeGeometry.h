#ifndef CSHAPEGEOMETRY_H
#define CSHAPEGEOMETRY_H

#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef int32_t (*ModelrGeometryCancelled)(void *context);

typedef struct {
    uint32_t target_faces, output_vertices, output_faces;
    uint32_t collapses, flips, locked_vertices, dense_rejected, intersection_rejected;
    double reduce_seconds, flip_seconds;
} ModelrGeometryStats;

/* Packed XYZ and triangle triples. Output capacity is the input vertex/face
 * count. Status: 0 success (including safe partial reduction), 1 cancelled,
 * 2 malformed input, 3 conservative fallback (caller retains input).
 * No output is published on nonzero status. Callback is synchronous. */
int32_t modelr_optimize_shape(const float *positions, uint32_t vertex_count,
                             const uint32_t *faces, uint32_t face_count,
                             const float *dense_positions, uint32_t dense_vertex_count,
                             const uint32_t *dense_faces, uint32_t dense_face_count,
                             float *out_positions, uint32_t *out_faces,
                             ModelrGeometryStats *stats,
                             ModelrGeometryCancelled cancelled, void *context);
#ifdef __cplusplus
}
#endif
#endif
