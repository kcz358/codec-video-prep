#ifndef CODEC_MOTION_H
#define CODEC_MOTION_H

#include <math.h>
#include "libavutil/frame.h"
#include "libavutil/mathematics.h"

#define CVR_MOTION_MAGIC 0x43564d56U
#define CVR_TARGET_MAGIC 0x43565254U
#define CVR_MOTION_CELL_SIZE 8
#define CVR_CODING_MAGIC 0x43564355U

typedef struct CvrMotionContext {
    uint32_t magic;
    int enabled;
    int max_frame;
    const uint8_t *frame_bitmap;
    int tolerance;
    int export_motion;
    int64_t start_time;
    AVRational frame_rate;
} CvrMotionContext;

typedef struct CvrMotionMap {
    uint32_t magic;
    int32_t version, width, height, cell_size;
    AVRational time_base;
    float cells[];
} CvrMotionMap;

typedef struct CvrCodingMap {
    uint32_t magic;
    int32_t version, width, height, cell_size;
    int32_t cells[];
} CvrCodingMap;

static inline int cvr_motion_requested(AVCodecContext *avctx, AVFrame *frame)
{
    const CvrMotionContext *ctx = avctx->opaque;
    int64_t fid;
    if (!ctx || ctx->magic != CVR_TARGET_MAGIC || !ctx->export_motion)
        return 0;
    if (frame->pts == AV_NOPTS_VALUE || ctx->frame_rate.num <= 0)
        return 1;
    fid = av_rescale_q(frame->pts - ctx->start_time, avctx->pkt_timebase,
                      av_inv_q(ctx->frame_rate));
    return fid >= 0 && fid <= ctx->max_frame && (!ctx->frame_bitmap || ctx->frame_bitmap[fid]);
}

static inline CvrMotionMap *cvr_motion_map(AVFrame *frame)
{
    int i;
    for (i = 0; i < frame->nb_side_data; i++) {
        AVFrameSideData *sd = frame->side_data[i];
        if (sd->type == AV_FRAME_DATA_SEI_UNREGISTERED && sd->size >= sizeof(CvrMotionMap)) {
            CvrMotionMap *map = (CvrMotionMap *)sd->data;
            if (map->magic == CVR_MOTION_MAGIC && map->version == 1)
                return map;
        }
    }
    return NULL;
}

static inline CvrCodingMap *cvr_coding_map(AVFrame *frame)
{
    int i;
    for (i = 0; i < frame->nb_side_data; i++) {
        AVFrameSideData *sd = frame->side_data[i];
        if (sd->type == AV_FRAME_DATA_SEI_UNREGISTERED && sd->size >= sizeof(CvrCodingMap)) {
            CvrCodingMap *map = (CvrCodingMap *)sd->data;
            if (map->magic == CVR_CODING_MAGIC && map->version == 1)
                return map;
        }
    }
    return NULL;
}

static inline int cvr_coding_init(AVCodecContext *avctx, AVFrame *frame)
{
    AVFrameSideData *sd;
    CvrCodingMap *map;
    int w = (frame->width + CVR_MOTION_CELL_SIZE - 1) / CVR_MOTION_CELL_SIZE;
    int h = (frame->height + CVR_MOTION_CELL_SIZE - 1) / CVR_MOTION_CELL_SIZE;
    if (!cvr_motion_requested(avctx, frame))
        return 0;
    sd = av_frame_new_side_data(frame, AV_FRAME_DATA_SEI_UNREGISTERED,
                               sizeof(*map) + (size_t)w * h * 5 * sizeof(int32_t));
    if (!sd)
        return AVERROR(ENOMEM);
    memset(sd->data, 0xff, sd->size);
    map = (CvrCodingMap *)sd->data;
    map->magic = CVR_CODING_MAGIC;
    map->version = 1;
    map->width = w;
    map->height = h;
    map->cell_size = CVR_MOTION_CELL_SIZE;
    return 0;
}

static inline void cvr_coding_store(AVFrame *frame, int x, int y, int size, int mode)
{
    CvrCodingMap *map = cvr_coding_map(frame);
    int gx, gy;
    if (!map)
        return;
    for (gy = y / map->cell_size; gy < FFMIN(map->height, (y + size) / map->cell_size); gy++) {
        for (gx = x / map->cell_size; gx < FFMIN(map->width, (x + size) / map->cell_size); gx++) {
            int32_t *cell = map->cells + ((size_t)gy * map->width + gx) * 5;
            cell[0] = x;
            cell[1] = y;
            cell[2] = size;
            cell[3] = size;
            cell[4] = mode;
        }
    }
}

static inline int cvr_motion_init(AVCodecContext *avctx, AVFrame *frame)
{
    AVFrameSideData *sd;
    CvrMotionMap *map;
    int w = (frame->width + CVR_MOTION_CELL_SIZE - 1) / CVR_MOTION_CELL_SIZE;
    int h = (frame->height + CVR_MOTION_CELL_SIZE - 1) / CVR_MOTION_CELL_SIZE;
    if (!cvr_motion_requested(avctx, frame))
        return 0;
    sd = av_frame_new_side_data(frame, AV_FRAME_DATA_SEI_UNREGISTERED,
                               sizeof(*map) + (size_t)w * h * 8 * sizeof(float));
    if (!sd)
        return AVERROR(ENOMEM);
    memset(sd->data, 0, sd->size);
    map = (CvrMotionMap *)sd->data;
    map->magic = CVR_MOTION_MAGIC;
    map->version = 1;
    map->width = w;
    map->height = h;
    map->cell_size = CVR_MOTION_CELL_SIZE;
    map->time_base = avctx->pkt_timebase;
    return 0;
}

static inline void cvr_motion_store(AVCodecContext *avctx, AVFrame *frame,
                                   int x, int y, int w, int h, int list,
                                   float dx, float dy, AVFrame *reference)
{
    CvrMotionMap *map = cvr_motion_map(frame);
    float dt = 0.0f;
    int gx, gy;
    if (!map || !reference)
        return;
    if (frame->pts != AV_NOPTS_VALUE && reference->pts != AV_NOPTS_VALUE)
        dt = (frame->pts - reference->pts) * av_q2d(map->time_base);
    for (gy = FFMAX(0, y / map->cell_size); gy < FFMIN(map->height, (y + h + map->cell_size - 1) / map->cell_size); gy++) {
        for (gx = FFMAX(0, x / map->cell_size); gx < FFMIN(map->width, (x + w + map->cell_size - 1) / map->cell_size); gx++) {
            float *cell = map->cells + ((size_t)gy * map->width + gx) * 8 + list * 4;
            float scale = fabsf(dt) > 1e-6f ? fabsf(dt) : 1.0f;
            float old_scale = fabsf(cell[2]) > 1e-6f ? fabsf(cell[2]) : 1.0f;
            if (!cell[3] || (dx * dx + dy * dy) / (scale * scale) >=
                            (cell[0] * cell[0] + cell[1] * cell[1]) / (old_scale * old_scale)) {
                cell[0] = dx;
                cell[1] = dy;
                cell[2] = dt;
                cell[3] = 1.0f;
            }
        }
    }
}

#endif
