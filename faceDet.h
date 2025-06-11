//
// Created by rfv56 on 2024/8/14.
//

#ifndef __FACEDET_H
#define __FACEDET_H
/* STD */
#include <iostream>
#include <vector>
#include <cmath>
#include <numeric>
#include <map>
#include <algorithm>
#include <string.h>
#include <set>

/*ingenic ivs*/
#include <ivs/ivs_common.h>
#include <ivs/ivs_interface.h>
#include <ivs/ivs_inf_faceDet.h>
//#include <ivs/ivs_inf_faceCap.h>

/*ingenic venus*/
#include "venus.h"

/*ingenic common*/
#include <imp/imp_ivs.h>
#include <imp/imp_log.h>
#include <imp/imp_common.h>
#include <imp/imp_system.h>
#include <imp/imp_framesource.h>
#include <imp/imp_encoder.h>
#include <imp/imp_isp.h>

/*custom*/
#include "sample-common.h"
#include "_1EuroFilter.h"
const float face_conf = 0.3f;

// 结构体：用于保存人脸信息
typedef struct face_box {
    magik::venus::Bbox_t face_roi;       // 人脸在图像中的位置和大小
    float conf;           //置信度
    int track_id;         // 跟踪人脸的ID
    int no_face_num;      // 连续未检测到该脸的帧数
    int valid;      // 连续未检测到该脸的帧数
    int live_status;
    int index;            // 与该面部相关的其他信息的索引
    float cached_area;    // 缓存的人脸面积，避免重复计算
} Face_box;

enum LiveStatus {
    LIVE = 1,          // 活体
    NON_LIVE = 0,     // 非活体
};

struct FaceFilter {
    _1EuroFilter<int, int64_t> x0_filter;
    _1EuroFilter<int, int64_t> y0_filter;
    _1EuroFilter<int, int64_t> x1_filter;
    _1EuroFilter<int, int64_t> y1_filter;

    FaceFilter(double Fcmin, double beta)
            : x0_filter(Fcmin, beta), y0_filter(Fcmin, beta),
              x1_filter(Fcmin, beta), y1_filter(Fcmin, beta) {}

    magik::venus::Bbox_t calculate(const magik::venus::Bbox_t &face_box, int64_t t_now) {
        float x0 = static_cast<float>(x0_filter.calculate(static_cast<int>(face_box.x0), t_now));
        float y0 = static_cast<float>(y0_filter.calculate(static_cast<int>(face_box.y0), t_now));
        float x1 = static_cast<float>(x1_filter.calculate(static_cast<int>(face_box.x1), t_now));
        float y1 = static_cast<float>(y1_filter.calculate(static_cast<int>(face_box.y1), t_now));

        return {x0, y0, x1, y1};
    };
};

int sample_ivs_facedet_init(int grp_num);

int sample_ivs_facedet_exit(int grp_num);

int sample_ivs_facedet_start(int grp_num, int chn_num, IMPIVSInterface **interface, int im_size);

int sample_ivs_facedet_stop(int chn_num, IMPIVSInterface *interface);

float calculateArea(const magik::venus::Bbox_t &box);

//void updateFaceBoxes(std::vector <Face_box> &face_boxes, facedet_param_output_t *result_det);
void updateFaceBoxes(std::vector <Face_box> &face_boxes, facedet_param_output_t *result_det , std::vector <Face_box> &face_boxes_buffer, std::pair<int, bool> non_live_flag);


Face_box findLargestAndClosestCenterFace(const std::vector <Face_box> &face_boxes, int image_width, int image_height);

void checkAndCorrectBox(magik::venus::Bbox_t &roi, int imageWidth, int imageHeight);

float get_conf(facedet_param_output_t *result_det, float &max_area_out);

int detectFace(IMPIVSInterface *interface, IMPFrameInfo *frameInfo, facedet_param_output_t **result);

int releaseFaceDetectionResult(IMPIVSInterface *interface, facedet_param_output_t **result);

float detect_conf(IMPIVSInterface *inf, IMPFrameInfo *frame, float &max_area_out);

int check_rotation_angle(IMPIVSInterface *facedet_interface, magik::venus::Tensor padding_tensor,
                         magik::venus::Tensor affine_tensor, int padding_size, magik::venus::BsExtendParam affine_param,
                         std::vector <magik::venus::Tensor> matrixs);

#endif //__FACEDET_H
