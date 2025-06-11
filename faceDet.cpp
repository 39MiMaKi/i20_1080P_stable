//
// Created by rfv56 on 2024/8/14.
//

#include "faceDet.h"
int sample_ivs_facedet_init(int grp_num) {
    int ret = 0;

    ret = IMP_IVS_CreateGroup(grp_num);
    if (ret < 0) {
        IMP_LOG_ERR(TAG, "IMP_IVS_CreateGroup(%d) failed\n", grp_num);
        return -1;
    }

    return 0;
}

int sample_ivs_facedet_exit(int grp_num) {
    int ret = 0;
    ret = IMP_IVS_DestroyGroup(grp_num);
    if (ret < 0) {
        IMP_LOG_ERR(TAG, "IMP_IVS_DestroyGroup(%d) failed\n", grp_num);
        return -1;
    }
    return 0;
}

int sample_ivs_facedet_start(int grp_num, int chn_num, IMPIVSInterface **interface, int im_size) {
    //check ivs version
    //FACEDET_VERSION_NUM defined in ivs_inf_faceDet.h .
    uint32_t facedet_ver = facedet_get_version_info();
    if (facedet_ver != FACEDET_VERSION_NUM) {
        printf("The version numbers of head file and lib do not match, head file version: %08x, lib version: %08x\n",
               FACEDET_VERSION_NUM, facedet_ver);
        return -1;
    }
    //check ivs version
    int ret = 0;
    facedet_param_input_t param;

    memset(&param, 0, sizeof(facedet_param_input_t));
    param.frameInfo.width = im_size; //recommend 720P
    param.frameInfo.height = im_size;

    param.model_path = "/lib/modules/face_det.bin";
    param.skip_num = 0;
    param.max_face_box = 5;
    param.sense = 3;
    param.detdist = 1;//改成3会立即引发错误
    param.switch_track = true;
    param.ptime = false;
    param.rot90 = false; // reserved
    param.switch_liveness = false; // reserved
    param.switch_face_pose = false; // reserved
    param.switch_face_blur = false; // reserved
    param.nmem_size = (int) (8.5 * 1024 * 1024);//8.5*1024*1024;
    //param.nmem_size = 0;
    param.share_mem_mode = 4;

    *interface = FaceDetInterfaceInit(&param);
    if (*interface == NULL) {
        IMP_LOG_ERR(TAG, "IMP_IVS_CreateGroup(%d) failed\n", grp_num);
        return -1;
    }

    ret = (*interface)->init(*interface);
    if (ret < 0) {
        printf("interface_init error\n");
        return -1;
    }

    return 0;
}

int sample_ivs_facedet_stop(int chn_num, IMPIVSInterface *interface) {
    FaceDetInterfaceExit(interface);
    return 0;
}



float calculateArea(const magik::venus::Bbox_t &box) {
    return (box.x1 - box.x0) * (box.y1 - box.y0);
}

void updateFaceBoxes(std::vector <Face_box> &face_boxes, facedet_param_output_t *result_det, std::vector <Face_box> &face_boxes_buffer,  std::pair<int, bool> non_live_flag) {
    std::vector<int> to_remove; // 用于保存需要删除的face_boxes的索引
    static const int threshold_to_remove = 10;  // 连续多少帧未检测到人脸后删除

    for (auto &face_box: face_boxes) {
        face_box.no_face_num++;
        if (face_box.track_id == non_live_flag.first && !non_live_flag.second) {
            face_box.live_status = LiveStatus::NON_LIVE; // 非活体
        } else {
            face_box.live_status = LiveStatus::LIVE; // 活体
        }
    }
    // 记录当前帧中出现的所有track_id
    std::set<int> current_frame_track_ids;

    // 遍历所有检测到的人脸
    for (int i = 0; i < result_det->count; i++) {
        // 忽略track_id为-1的人脸 什么情况是-1
        if (result_det->face[i].track_id == -1) {
            continue;
        }

        // 忽略class_id不是0的人脸
        if (result_det->face[i].class_id != 0) {
            continue;
        }

        if (result_det->face[i].confidence > face_conf) {
            current_frame_track_ids.insert(result_det->face[i].track_id);
            // 计算人脸的ROI
            magik::venus::Bbox_t this_face_ROI = {
                    result_det->face[i].show_box.ul.x,
                    result_det->face[i].show_box.ul.y,
                    result_det->face[i].show_box.br.x,
                    result_det->face[i].show_box.br.y
            };

            bool found = false;
            // 在face_boxes中查找该人脸
            for (int j = 0; j < face_boxes.size(); j++) {

                // 如果找到了匹配的人脸
                if (face_boxes.at(j).track_id == result_det->face[i].track_id) {
                    face_boxes.at(j).face_roi = this_face_ROI;
                    face_boxes.at(j).no_face_num = 0;
                    face_boxes.at(j).cached_area = calculateArea(this_face_ROI); // 更新缓存的面积
                    face_boxes.at(j).conf = result_det->face[i].confidence;
                    found = true;
                    break;
                }
            }

            // 如果未在face_boxes中找到该人脸，则添加新的Face_box
            if (!found) {
                bool found_in_buffer = false;
                for (auto &buffer_face : face_boxes_buffer) {
                    if (buffer_face.track_id == result_det->face[i].track_id) {
                        buffer_face.face_roi = this_face_ROI;
                        buffer_face.cached_area = calculateArea(this_face_ROI);
                        buffer_face.conf = result_det->face[i].confidence;
                        buffer_face.valid++;
                        found_in_buffer = true;
                    }
                }
                if (!found_in_buffer) {
                    Face_box new_face;
                    new_face.face_roi = this_face_ROI;
                    new_face.track_id = result_det->face[i].track_id;
                    new_face.no_face_num = 0;
                    new_face.valid = 0;
                    new_face.live_status = LiveStatus::LIVE;
                    new_face.index = i;
                    new_face.cached_area = calculateArea(this_face_ROI);
                    new_face.conf = result_det->face[i].confidence;
                    face_boxes_buffer.push_back(new_face);
                }


                for (int i = face_boxes_buffer.size() - 1; i >= 0; i--) {
                    if (current_frame_track_ids.find(face_boxes_buffer[i].track_id) == current_frame_track_ids.end()) {
                        std::cout << "Removing track_id " << face_boxes_buffer[i].track_id << " from buffer (not detected in current frame)" << std::endl;
                        face_boxes_buffer.erase(face_boxes_buffer.begin() + i);
                    }
                }

                for (int i = face_boxes_buffer.size() - 1; i >= 0; i--) {
//                    std::cout<<"No."<<i<<","<<"valid == "<<face_boxes_buffer[i].valid<<std::endl;
                    if (face_boxes_buffer[i].valid > 5) {
                        face_boxes.push_back(face_boxes_buffer[i]);
                        std::cout << "Face with track ID " << face_boxes_buffer[i].track_id
                                  << " moved from buffer to face_boxes (valid > 5)" << std::endl;
                        face_boxes_buffer.erase(face_boxes_buffer.begin() + i);
                    }
                }


            }
        }
    }

    // 删除连续多帧未检测到的人脸
    for (int i = face_boxes.size() - 1; i >= 0; i--) {
        if (face_boxes[i].no_face_num > threshold_to_remove) {
            face_boxes.erase(face_boxes.begin() + i);
        }
    }
}

Face_box findLargestAndClosestCenterFace(const std::vector<Face_box>& face_boxes, int image_width, int image_height) {
    if (face_boxes.empty()) {
        return {};
    }

    // 1. 将人脸分为“活体”和“非活体”两个组
    std::vector<Face_box> live_faces;
    std::vector<Face_box> non_live_faces;
    for (const auto& box : face_boxes) {
        if (box.live_status != LiveStatus::NON_LIVE) {
            live_faces.push_back(box);
        } else {
            non_live_faces.push_back(box);
        }
    }

    // 定义核心选择逻辑，避免代码重复
    auto select_best_face = [&](const std::vector<Face_box>& candidates) -> Face_box {
        // 按面积降序排序
        std::vector<Face_box> sorted_boxes = candidates;
        std::sort(sorted_boxes.begin(), sorted_boxes.end(),
                  [](const Face_box& a, const Face_box& b) {
                      return a.cached_area > b.cached_area;
                  });

        // 选取前三个（或更少）
        int count = std::min(3, static_cast<int>(sorted_boxes.size()));
        std::vector<Face_box> top_faces(sorted_boxes.begin(), sorted_boxes.begin() + count);

        // 计算图像中心
        const float center_x = image_width / 2.0f;
        const float center_y = image_height / 2.0f;

        // 在候选者中选择最接近中心的
        Face_box closest_face = top_faces[0];
        float min_dist_sq = std::numeric_limits<float>::max();

        for (const auto& face : top_faces) {
            float face_center_x = (face.face_roi.x1 + face.face_roi.x0) / 2.0f;
            float face_center_y = (face.face_roi.y1 + face.face_roi.y0) / 2.0f;
            float dx = face_center_x - center_x;
            float dy = face_center_y - center_y;
            float dist_sq = dx * dx + dy * dy;

            if (dist_sq < min_dist_sq) {
                min_dist_sq = dist_sq;
                closest_face = face;
            }
        }
        return closest_face;
    };

    // 2. 根据新逻辑决定使用哪个组
    if (!live_faces.empty()) {
        // 如果存在活体人脸，则在活体中进行选择
        return select_best_face(live_faces);
    } else {
        // 如果没有任何活体人脸（但列表不为空），则在非活体中进行选择
        return select_best_face(non_live_faces);
    }
}



void checkAndCorrectBox(magik::venus::Bbox_t &roi, int imageWidth, int imageHeight) {//这个函数太笨了吧

    // 先确保x0 < x1 和 y0 < y1
    if (roi.x0 > roi.x1) {
        std::swap(roi.x0, roi.x1);
    }
    if (roi.y0 > roi.y1) {
        std::swap(roi.y0, roi.y1);
    }

    //计算ROI长宽
    float roiWidth = roi.x1 - roi.x0;
    float roiHeight = roi.y1 - roi.y0;

    //计算ROI中心
    float centerX = roi.x0 + roiWidth / 2.0f;
    float centerY = roi.y0 + roiHeight / 2.0f;

    // 增加20%的padding
    float paddingWidth = roiWidth * 0.05f;
    float paddingHeight = roiHeight * 0.05f;
    roi.x0 -= paddingWidth;
    roi.x1 += paddingWidth;
    roi.y0 -= paddingHeight;
    roi.y1 += paddingHeight;

    // 重新计算ROI的宽度和高度
    roiWidth = roi.x1 - roi.x0;
    roiHeight = roi.y1 - roi.y0;

    // 确保ROI的宽度和高度相等
    float newLength = std::max(roiWidth, roiHeight);

    // 限制 newLength 使其不超过图像尺寸
    newLength = std::min(newLength, static_cast<float>(imageWidth));
    newLength = std::min(newLength, static_cast<float>(imageHeight));

    // 使用新的 newLength 更新 ROI
    roi.x0 = centerX - newLength / 2.0f;
    roi.y0 = centerY - newLength / 2.0f;
    roi.x1 = roi.x0 + newLength;
    roi.y1 = roi.y0 + newLength;

    // 确保框坐标在图像范围内
    if (roi.x0 < 0) {
        roi.x0 = 0;
        roi.x1 = newLength;
    }
    if (roi.y0 < 0) {
        roi.y0 = 0;
        roi.y1 = newLength;
    }

    if (roi.x1 > imageWidth) {
        roi.x1 = imageWidth - 1;
        roi.x0 = roi.x1 - newLength;
    }
    if (roi.y1 > imageHeight) {
        roi.y1 = imageHeight - 1;
        roi.y0 = roi.y1 - newLength;
    }

    if (roi.x0 > imageWidth) {
        roi.x0 = imageWidth - 1;
    }
    if (roi.y0 > imageHeight) {
        roi.y0 = imageHeight - 1;
    }

    // 将坐标转换为整数
    int int_x0 = static_cast<int>(roi.x0);
    int int_y0 = static_cast<int>(roi.y0);
    int int_x1 = static_cast<int>(roi.x1);
    int int_y1 = static_cast<int>(roi.y1);

    // 确保坐标是偶数
    int_x0 = (int_x0 % 2 == 0) ? int_x0 : int_x0 + 1;
    int_y0 = (int_y0 % 2 == 0) ? int_y0 : int_y0 + 1;
    int_x1 = (int_x1 % 2 == 0) ? int_x1 : int_x1 - 1;
    int_y1 = (int_y1 % 2 == 0) ? int_y1 : int_y1 - 1;

    // 最后，再将这些整数坐标赋值回 roi 的浮点数坐标
    roi.x0 = static_cast<float>(int_x0);
    roi.y0 = static_cast<float>(int_y0);
    roi.x1 = static_cast<float>(int_x1);
    roi.y1 = static_cast<float>(int_y1);
}

float get_conf(facedet_param_output_t *result_det, float &max_area_out) {//其实应该对比每个方向的面积是否近似 面积已经输出了
    float max_area = 0.0f;
    float corresponding_metric = 0.0f;  // 与最大面积对应的度量值

    for (int i = 0; i < result_det->count; i++) {
        if (result_det->face[i].class_id != 0)//只有ID是0才是人脸
            continue;

        if (result_det->face[i].confidence > face_conf) {
            magik::venus::Bbox_t this_face_ROI = {
                    result_det->face[i].show_box.ul.x,
                    result_det->face[i].show_box.ul.y,
                    result_det->face[i].show_box.br.x,
                    result_det->face[i].show_box.br.y
            };

            float area = calculateArea(this_face_ROI);
            float metric = result_det->face[i].confidence;;  // 置信度评分

            if (area > max_area) {
                max_area = area;
                corresponding_metric = metric;
            }
        }
    }

    max_area_out = max_area;  // 更新外部变量
//    std::cout << "conf = " << corresponding_metric << "," << result_det->count << std::endl;//每个方向找面积最大的人脸对应的置信度
    return corresponding_metric;
}

int detectFace(IMPIVSInterface *interface, IMPFrameInfo *frameInfo, facedet_param_output_t **result) {
    int ret = interface->preProcessSync(interface, frameInfo);
    if (ret < 0) {
        IMP_LOG_ERR(TAG, "preProcessSync_err\n");
        return ret; // 返回错误码
    }

    ret = interface->processAsync(interface, frameInfo);
    if (ret < 0) {
        IMP_LOG_ERR(TAG, "processAsync_err\n");
        return ret; // 返回错误码
    }

    ret = interface->getResult(interface, (void **) result);
    if (ret < 0) {
        IMP_LOG_ERR(TAG, "getResult_err\n");
        return ret; // 返回错误码
    }

    return 0; // 成功执行
}

int releaseFaceDetectionResult(IMPIVSInterface *interface, facedet_param_output_t **result) {
    int ret = interface->releaseResult(interface, (void **) result);
    if (ret < 0) {
        IMP_LOG_ERR(TAG, "releaseResult failed\n");
        return ret; // 返回错误码
    }

    return 0; // 成功执行
}

float detect_conf(IMPIVSInterface *inf, IMPFrameInfo *frame, float &max_area_out) {//把检测 分析 清空 结合到一起了
    facedet_param_output_t *facedet_result = NULL;

    // 使用封装的detectFace函数进行人脸检测
    int ret = detectFace(inf, frame, &facedet_result);
    if (ret != 0) {
        IMP_LOG_ERR(TAG, "detectFace failed\n");
        return -1.0f;
    }

    // 调用get_conf函数以获取置信度和最大面积
    float conf = get_conf(facedet_result, max_area_out);

    // 使用封装的releaseFaceDetectionResult函数释放检测结果
    ret = releaseFaceDetectionResult(inf, &facedet_result);
    if (ret != 0) {
        IMP_LOG_ERR(TAG, "releaseFaceDetectionResult failed\n");
        return -1.0f;
    }

    return conf;
}

int check_rotation_angle(IMPIVSInterface *facedet_interface, magik::venus::Tensor padding_tensor,
                         magik::venus::Tensor affine_tensor, int padding_size, magik::venus::BsExtendParam affine_param,
                         std::vector <magik::venus::Tensor> matrixs) {
    bool faceDetected = false;
    int ret = 0;
    std::map<int, float> accumulated_scores = {{0,   0.0f},
                                               {45,  0.0f},
                                               {90,  0.0f},
                                               {135, 0.0f},
                                               {180, 0.0f},
                                               {225, 0.0f},
                                               {270, 0.0f},
                                               {315, 0.0f}};

    // 对每个旋转角度执行一次检测
    for (int i = 0; i < matrixs.size(); i++) {
        float max_area = 0.0f;  // 每次旋转初始化
        ret = warp_affine(padding_tensor, affine_tensor, matrixs.at(i), &affine_param);

        IMPFrameInfo nv12_frameinfo;
        nv12_frameinfo.width = padding_size;
        nv12_frameinfo.height = padding_size;
        nv12_frameinfo.virAddr = (uint32_t) affine_tensor.mudata<uint8_t>();
        nv12_frameinfo.pixfmt = PIX_FMT_NV12;

        float conf = detect_conf(facedet_interface, &nv12_frameinfo, max_area);

        if (max_area > 0.0f) {  // 检查是否在某个角度下检测到人脸
            faceDetected = true;
        }

        accumulated_scores[i * 45] = conf;  // 假设matrixs的索引与角度乘以45对应
    }

    if (!faceDetected) {
        return -1;  // 如果没有检测到人脸，返回-1
    }

    int best_angle = std::max_element(accumulated_scores.begin(), accumulated_scores.end(),
                                      [](const std::pair<const int, float> &p1, const std::pair<const int, float> &p2) {
                                          return p1.second < p2.second;
                                      })->first;

    return best_angle;
}
