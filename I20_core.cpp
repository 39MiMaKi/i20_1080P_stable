#pragma once

#include "I20_core.h"

class HistogramEqualization {
public:
    // 重载 operator() 使得类可以像函数一样被调用
    void operator()(magik::venus::Tensor &tensor) {
        // 获取图像的尺寸信息
        auto shape = tensor.shape();
        int width = shape[2];
        int height = shape[1];

        // 提取 NV12 格式的 Y 分量（灰度图）
        uint8_t *y_data = tensor.mudata<uint8_t>();
        cv::Mat gray_image(height, width, CV_8UC1, y_data);

        // 进行自适应直方图均衡化
        cv::Mat equalized_gray_image;
        cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE();
        clahe->setClipLimit(4.0); // 你可以调整这个剪辑限制来控制均衡化的强度
        clahe->apply(gray_image, equalized_gray_image);

        // 将均衡化后的灰度图拷贝回 NV12 图像的 Y 分量
        std::memcpy(y_data, equalized_gray_image.data, height * width * sizeof(uint8_t));
    }
};

static int thread_NPU() {
    /*set CPU affinity*/
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(0, &mask);
    if (sched_setaffinity(0, sizeof(mask), &mask) == -1) {
        printf("warning: could not set CPU affinity, continuing...\n");
    }

    /*set thread name*/
    prctl(PR_SET_NAME, "thread_NPU");
    printf("\nNPU start!");

    /*parameter of 1EuroFilter*/
    const double face_Fcmin = 0.00001;
    const double face_beta = 0.00000001;
    FaceFilter face_filter(face_Fcmin, face_beta);

    int ret = 0;

    IMPFrameInfo *frame = NULL;//意义不明
    IMPFrameInfo rotation_frameinfo;
    IMPIVSInterface *facecap_interface = NULL;
    facedet_param_output_t *facedet_result = NULL;
    std::vector <Face_box> face_boxes;
    Face_box best_face_box;
    best_face_box.track_id = -2;//意义不明的-2
    static int64_t t_now = 0;
    static int previous_largest_face_id = -1; // Assuming -1 means no face detected previously
    static int rotation_angle = -1;
    magik::venus::Bbox_t roi = {0, 0, 0, 0};
    magik::venus::Bbox_t roi_nopad = {0, 0, 0, 0};
    cv::Point2f *scores = new cv::Point2f(0.0f, 0.0f);
    cv::Point2f NPU_scores;
    bool sleep_flag = true;
    bool bug_flag = false;
    cv::Point2f *mask_scores = new cv::Point2f(0.0f, 0.0f);

    mask_VoteSystem maskVoteSystem;

    /*size*/
    const int patch_wh = 224;
    int padding_wh = std::max(npu_size.width, npu_size.height);
    cv::Size padding_size = cv::Size(padding_wh, padding_wh);
    static int NV12_mem_size = npu_size.height * npu_size.width * 1.5 * sizeof(uchar);
    static int patch_mem_size = patch_wh * patch_wh;

    /*venus Init*/
    ret = venus::venus_init();
    if (ret < 0) {
        fprintf(stderr, "venus init failed.\n");
        exit(0);
    }

    /*padding Para*/
    magik::venus::BsExtendParam padding_param;
    padding_param.pad_val = 0;
    padding_param.coef_off_enable = false;//禁用色彩校正
    padding_param.pad_type = magik::venus::BsPadType::SYMMETRY;//上下对称填充
    padding_param.in_layout = magik::venus::ChannelLayout::NV12;//输入类型
    padding_param.out_layout = magik::venus::ChannelLayout::NV12;//输出类型

    /*full rotation Param*/
    magik::venus::BsExtendParam full_rotation_param;
    full_rotation_param.pad_val = 0;
    full_rotation_param.coef_off_enable = false;//禁用色彩校正
    full_rotation_param.pad_type = magik::venus::BsPadType::NONE;//旋转不涉及填补
    full_rotation_param.in_layout = magik::venus::ChannelLayout::NV12;//输入类型
    full_rotation_param.out_layout = magik::venus::ChannelLayout::NV12;//输出类型

    /*crop resize Para*/
    magik::venus::BsExtendParam crop_resize_param;
    crop_resize_param.pad_val = 0;
    crop_resize_param.coef_off_enable = false;//禁用颜色校正
    crop_resize_param.pad_type = magik::venus::BsPadType::BOTTOM_RIGHT;//数据增强里是这么做的
    crop_resize_param.in_layout = magik::venus::ChannelLayout::NV12;//输入类型
    crop_resize_param.out_layout = magik::venus::ChannelLayout::NV12;//输出类型

    /*tensors*/
    magik::venus::Tensor full_image({1, npu_size.height, npu_size.width, 1},
                                    magik::venus::TensorFormat::NV12);//这里的 height 不需要 * 1.5
    magik::venus::Tensor padding_full_image({1, padding_wh, padding_wh, 1}, magik::venus::TensorFormat::NV12);
    magik::venus::Tensor affine_full_image({1, padding_wh, padding_wh, 1}, magik::venus::TensorFormat::NV12);
    magik::venus::Tensor crop_resize_patch({1, patch_wh, patch_wh, 1}, magik::venus::TensorFormat::NV12);
    std::vector <magik::venus::Bbox_t> boxs;
    std::vector <venus::Tensor> tensors;
    //uint8_t* gray_addr = gray_img.mudata<uint8_t>();//bug?我不理解这个为什么会引发错误  answer:tensor指向的位置可能会变的

    /*load model*/
    HistogramEqualization histogram_equalizer;
    std::unique_ptr <venus::BaseNet> model;
    std::string model_path = "/lib/modules/sleep_0822.bin";
    model = venus::net_create(magik::venus::TensorFormat::NHWC);
    ret = model->load_model(model_path.c_str());
    if (ret < 0) {
        fprintf(stderr, "load sleep model failed.\n");
        return NULL;
    }

    std::unique_ptr <venus::BaseNet> model_mask;
    std::string model_mask_path = "/lib/modules/model_mask_0827_pub.bin";
    model_mask = venus::net_create(magik::venus::TensorFormat::NHWC);
    ret = model_mask->load_model(model_mask_path.c_str());
    if (ret < 0) {
        fprintf(stderr, "load mask model failed.\n");
        return NULL;
    }

    /*get model input*/
    auto model_input_ptr = model->get_input(0);
    uint8_t *model_input_addr = model_input_ptr.get()->mudata<uint8_t>();
    model_input_ptr->reshape({1, patch_wh, patch_wh, 4});//venus NHWC只支持4通道输入
    std::memset((void *) model_input_addr, 0, patch_wh * patch_wh * 4);


    auto model_mask_input_ptr = model_mask->get_input(0);
    uint8_t *model_mask_input_addr = model_mask_input_ptr.get()->mudata<uint8_t>();
    model_mask_input_ptr->reshape({1, patch_wh, patch_wh, 4});//venus NHWC只支持4通道输入
    std::memset((void *) model_mask_input_addr, 0, patch_wh * patch_wh * 4);

    /*load model for IVS*/
    sample_ivs_facedet_init(grp_num);

    sample_ivs_facedet_start(grp_num, chn_for_npu, &facecap_interface, padding_wh);

    /*gen rotation matrices*/
    std::vector <magik::venus::Tensor> full_rotation_matrices;
    float centerX = padding_wh / 2.0;
    float centerY = padding_wh / 2.0;
    int angles[] = {0, 45, 90, 135, 180, 225, 270, 315};

    for (int angle: angles) {
        magik::venus::Tensor matrix({1, 2, 3, 1}, magik::venus::TensorFormat::NHWC);
        magik::venus::get_affine_rotation_matrix(angle, 1, centerX, centerY, matrix.mudata<float>());
        full_rotation_matrices.push_back(matrix);
    }

    std::vector <magik::venus::Tensor> patch_rotation_matrices;

    bool detect_sleep = false;
    bool detect_mask = false;
    bool detect_face = false;
    cv::Rect roi_rect = cv::Rect(0, 0, 0, 0);
    float vote_score = -2;//意义不明的-2
    float mask_vote_score = -2;
    double t_last = (double) cv::getTickCount();
    int frame_counter = 0; // 用于计数帧号
    for (int frame_idx = 0; run_flag.load(std::memory_order_acquire); frame_idx++) {
        /*check rotation angle*/
//        best_face_box.track_id = previous_largest_face_id;
        if (best_face_box.track_id != previous_largest_face_id) {
            std::cout << "current ID = " << best_face_box.track_id << " previous ID = " << previous_largest_face_id
                      << std::endl;
            rotation_angle = -1;
            face_boxes.clear();
            detect_sleep = true;
            roi_rect = cv::Rect(0, 0, 0, 0);
            det_angle_flag.store(true, std::memory_order_release);
            /*ID has changed, detect direction*/
            std::map<int, int> angleVotes;

            {
//                std::lock_guard <std::mutex> lock(npu_raw_mutex);
                for (int i = 0; i < fps / 5; i++)//检测5次 并不是连续5帧，因为每次检测耗时较长
                {
                    /*get a NV12 frame*/
                    ret = IMP_FrameSource_GetFrameEx(chn_for_npu, &frame);
                    if (ret < 0) {
                        printf("IMP_FrameSource_GetFrame failed\n");
                        return NULL;
                    }
                    magik::venus::memcopy((void *) full_image.mudata<uint8_t>(), (void *) frame->virAddr,
                                          NV12_mem_size);

                    /*padding & affine*/
                    ret = warp_resize(full_image, padding_full_image, &padding_param);
                    ret = warp_affine(padding_full_image, affine_full_image,
                                      full_rotation_matrices.at(rotation_angle / 45), &full_rotation_param);

                    int detectedAngle = check_rotation_angle(facecap_interface, padding_full_image, affine_full_image,
                                                             padding_wh, full_rotation_param, full_rotation_matrices);

                    ret = IMP_FrameSource_ReleaseFrameEx(chn_for_npu, frame);
                    if (ret < 0) {
                        printf("IMP_FrameSource_ReleaseFrame failed\n");
                        return NULL;
                    }

                    // 如果检测到有效的角度，则对该角度进行投票
                    if (detectedAngle != -1) {
                        angleVotes[detectedAngle]++;
                    }
                }
            }

            // 找出获得最多票的角度
            int maxVotesAngle = 0;
            for (const auto &vote: angleVotes) {
                if (vote.second > maxVotesAngle) {
                    rotation_angle = vote.first;
                    maxVotesAngle = vote.second;
                }
            }

            // 打印最终选定的角度
            std::cout << "Best detected angle: " << rotation_angle << " with " << maxVotesAngle << " votes."
                      << std::endl;

            if (rotation_angle == -1) {
                set_Auto_EXP();//防止过曝欠曝导致检测不到
                continue;//检测不出来就一直检测
            }

            det_angle_flag.store(false, std::memory_order_release);

            /*start cooling*/
            std::map<int, int> faceIdVotes;
            for (int i = 0; i < fps; ++i) {
                /*get a NV12 frame*/
                ret = IMP_FrameSource_GetFrameEx(chn_for_npu, &frame);
                if (ret < 0) {
                    printf("IMP_FrameSource_GetFrame failed\n");
                    return NULL;
                }

                t_now = frame->timeStamp;
                magik::venus::memcopy((void *) full_image.mudata<uint8_t>(), (void *) frame->virAddr,
                                      NV12_mem_size);

                /*padding & affine*/
                ret = warp_resize(full_image, padding_full_image, &padding_param);
                ret = warp_affine(padding_full_image, affine_full_image, full_rotation_matrices.at(rotation_angle / 45),
                                  &full_rotation_param);

                rotation_frameinfo.width = padding_wh;
                rotation_frameinfo.height = padding_wh;
                rotation_frameinfo.virAddr = (uint32_t) affine_full_image.mudata<uint8_t>();
                rotation_frameinfo.pixfmt = PIX_FMT_NV12;

                int ret = detectFace(facecap_interface, &rotation_frameinfo, &facedet_result);
                updateFaceBoxes(face_boxes, facedet_result);
                ret = releaseFaceDetectionResult(facecap_interface, &facedet_result);
                ret = IMP_FrameSource_ReleaseFrameEx(chn_for_npu, frame);
                if (ret < 0) {
                    printf("IMP_FrameSource_ReleaseFrame failed\n");
                    return NULL;
                }

                if (!face_boxes.empty())
                    best_face_box = findLargestAndClosestCenterFace(face_boxes, padding_wh, padding_wh);

                //不等冷却 直接传出去
                roi = best_face_box.face_roi;
                if (calculateArea(roi) != 0) {
                    roi = face_filter.calculate(roi, t_now);

                    int x = static_cast<int>(roi.x0);//npu的分辨率是960*540
                    int y = static_cast<int>(roi.y0);
                    int width = static_cast<int>(roi.x1 - roi.x0);
                    int height = static_cast<int>(roi.y1 - roi.y0);//这里是按照大图算的坐标，得换算回去
                    cv::Rect face_roi = rotateFaceBox(cv::Rect(x, y, width, height), rotation_angle, npu_size,
                                                      padding_size);
                    cv::Rect chest_roi = calculateChestBox(cv::Rect(x, y, width, height), rotation_angle, npu_size,
                                                           padding_size);

                    {
                        std::lock_guard <std::mutex> lock(npu_data_mutex);
                        NPU_data.face_ROI = cv::Rect(face_roi.x * 2, face_roi.y * 2, face_roi.width * 2,
                                                     face_roi.height * 2);//960 -> 1080
                        NPU_data.chest_ROI = cv::Rect(chest_roi.x * 2, chest_roi.y * 2, chest_roi.width * 2,
                                                      chest_roi.height * 2);//960 -> 1080
                    }
                }

                // 进行投票 为什么还要再投票一次
                if (best_face_box.track_id != -1) { // 确保track_id有效
                    faceIdVotes[best_face_box.track_id]++;
                }
            }

            // 确定获得最多票数的ID
            int mostVotedId = -1;
            int maxVotesId = 0;
            for (const auto &vote: faceIdVotes) {
                if (vote.second > maxVotesId) {
                    mostVotedId = vote.first;
                    maxVotesId = vote.second;
                }
            }
            previous_largest_face_id = mostVotedId; // Update the previous ID
            std::cout << "Selected ID: " << mostVotedId << " with " << maxVotesId << " votes." << std::endl;
            continue;
        }

        /*下面是正常流程*/
        /*get a NV12 frame*/
        ret = IMP_FrameSource_GetFrameEx(chn_for_npu, &frame);
        if (ret < 0) {
            printf("IMP_FrameSource_GetFrame failed\n");
            return NULL;
        }
        t_now = frame->timeStamp;

        // calculate FPS
        double t_now_ = (double) cv::getTickCount();
        double t_s = (t_now_ - t_last) / cv::getTickFrequency();
        real_fps_NPU = 1 / t_s;
        t_last = t_now_;

        /*这步copy可能是不必要的 是否可以让tensor直接指向viraddr answer:不能，tensor只能指向nmem上的地址*/
        magik::venus::memcopy((void *) full_image.mudata<uint8_t>(), (void *) frame->virAddr, NV12_mem_size);

        /*padding & affine*/
        ret = warp_resize(full_image, padding_full_image, &padding_param);
        ret = warp_affine(padding_full_image, affine_full_image, full_rotation_matrices.at(rotation_angle / 45),
                          &full_rotation_param);

        rotation_frameinfo.width = padding_wh;
        rotation_frameinfo.height = padding_wh;
        rotation_frameinfo.virAddr = (uint32_t) affine_full_image.mudata<uint8_t>();
        rotation_frameinfo.pixfmt = PIX_FMT_NV12;

        if (frame_idx % 4 == 1) {
            detect_face = true;

        } else {
            detect_face = false;
        }
        detect_face = true;

        /*detect face*/
        int ret = detectFace(facecap_interface, &rotation_frameinfo, &facedet_result);

        updateFaceBoxes(face_boxes, facedet_result);
        ret = releaseFaceDetectionResult(facecap_interface, &facedet_result);
        ret = IMP_FrameSource_ReleaseFrameEx(chn_for_npu, frame);
        if (ret < 0) {
            printf("IMP_FrameSource_ReleaseFrame failed\n");
            return NULL;
        }

        best_face_box = findLargestAndClosestCenterFace(face_boxes, padding_wh, padding_wh);//是不是padding size更合适
        //std::cout<<"track_id"<<best_face_box.track_id<<"     pre_id    "<<previous_largest_face_id<<std::endl;

        roi = best_face_box.face_roi;

        //std::cout<<"frame_idx "<<frame_idx<<std::endl;
        // 每隔 9 帧进行一次睡眠检测
        if (frame_idx % 18 == 0) {

            detect_sleep = true;
        } else {
            detect_sleep = false;
        }

        // 每隔 9 帧进行一次遮挡检测
        if (frame_idx % 18 == 9) {
            detect_mask = true;
        } else {
            detect_mask = false;
        }

        // 固定
//        roi = {400,400,600,600};
//        det_angle_flag.store(false, std::memory_order_release);
        //

        if (calculateArea(roi) != 0) {
            bug_flag = false;
            // 检测到人脸
            roi = face_filter.calculate(roi, t_now);
            cv::Rect temp_rect(roi.x0, roi.y0, roi.x1 - roi.x0, roi.y1 - roi.y0);
            cv::Rect intersection = temp_rect & roi_rect;
            cv::Rect unionRect = temp_rect | roi_rect;
            float iou = static_cast<float>(intersection.area()) / static_cast<float>(unionRect.area());
            if (iou < 0.6f) {  // 当交集/并集小于0.6时，更新ROI
                roi_rect = temp_rect;
            }

            roi_nopad.x0 = roi_rect.x;
            roi_nopad.y0 = roi_rect.y;
            roi_nopad.x1 = roi_rect.x + roi_rect.width;
            roi_nopad.y1 = roi_rect.y + roi_rect.height;
            // 处理人脸区域的 ROI
            roi = roi_nopad;

            int width = static_cast<int>(roi.x1 - roi.x0);
            int height = static_cast<int>(roi.y1 - roi.y0);
            if (width < 55 || height < 55) {
                sleep_flag = false;
            } else {
                sleep_flag = true;
            }

            // 计算中心点
            int center_x = roi.x0 + (roi.x1 - roi.x0) / 2;
            int center_y = roi.y0 + (roi.y1 - roi.y0) / 2;

            if (detect_sleep) {
                histogram_equalizer(affine_full_image);
                // 计算缩小后的ROI
                int sleep_width = static_cast<int>((roi.x1 - roi.x0) * 0.8f); // 宽度缩小为80%
                int sleep_height = static_cast<int>((roi.y1 - roi.y0) * 0.8f); // 高度缩小为80%

                // 调整ROI的边界，使其缩小为原始大小的80%
                roi.x0 = center_x - (sleep_width >> 1);
                roi.y0 = center_y - (sleep_height >> 1);
                roi.x1 = center_x + (sleep_width >> 1);
                roi.y1 = center_y + (sleep_height >> 1);


                // 睡眠检测
                checkAndCorrectBox(roi, padding_wh, padding_wh);

                // 裁剪人脸区域
                boxs.clear();
                boxs.push_back(roi);
                tensors.clear();
                tensors.push_back(crop_resize_patch);
                ret = crop_resize(affine_full_image, tensors, boxs, &crop_resize_param);

                uint8_t *gray_addr = crop_resize_patch.mudata<uint8_t>();
                cv::Mat gray_image(patch_wh, patch_wh, CV_8UC1, gray_addr);  // 创建 Mat 对象
                /* cv::Mat nv12_image(patch_wh + patch_wh / 2, patch_wh, CV_8UC1, gray_addr);
                 cv::Mat bgr_image;
                 cv::cvtColor(nv12_image, bgr_image, cv::COLOR_YUV2BGR_NV12);*/

                // 处理全图的裁剪和保存
                /*boxs.clear();
                 boxs.push_back(roi_full); // 使用全图 ROI
                 magik::venus::Tensor full_image_crop({1, 540, 960, 1}, magik::venus::TensorFormat::NV12); // 这里指定全图的尺寸
                 tensors.clear();
                 tensors.push_back(full_image_crop);
                 ret = crop_resize(affine_full_image, tensors, boxs, &crop_resize_param);

                 uint8_t *full_gray_addr = full_image_crop.mudata<uint8_t>();
                 cv::Mat full_nv12_image(540 + 540 / 2, 960, CV_8UC1, full_gray_addr); // 使用全图尺寸
                 cv::Mat full_bgr_image;
                 cv::cvtColor(full_nv12_image, full_bgr_image, cv::COLOR_YUV2BGR_NV12);

                 std::ostringstream full_filename;
                 full_filename << "/opt/sd/data2/img/full_" << frame_counter << ".jpg";

                 // 保存全图到 SD 卡
                 if (cv::imwrite(full_filename.str(), full_bgr_image)) {
                     std::cout << "Full image saved successfully to " << full_filename.str() << std::endl;
                 } else {
                     std::cerr << "Failed to save full image" << std::endl;
                 }*/

                frame_counter++; // 增加帧计数器

                // 将人脸区域的灰度数据传递给模型
                for (int i = 0; i < patch_mem_size; ++i)
                    model_input_addr[i * 4] = gray_addr[i];

                /*run mobile net*/
                model->run();

                /*get output*/
                std::unique_ptr<const venus::Tensor> output_ptr = model->get_output(0);
                magik::venus::memcopy(scores, (void *) output_ptr.get()->mudata<float>(), 2 * sizeof(float));
                //std::cout << "Mode output scores: " << scores[0] << "," << scores[1] << std::endl;
                softmax(scores);
                NPU_scores = *scores;
                // 结束
                std::cout << "frame idx:" << frame_idx << "sleep_score = " << scores->x << "," << scores->y << ","
                          << (scores->x > scores->y ? "sleep" : "awake") << std::endl;
            }


            if (detect_mask) {
                // 计算120%的ROI用于遮脸检测
                int mask_new_width = static_cast<int>(width * 0.8f); // 宽度放大为120%
                int mask_new_height = static_cast<int>(height * 0.8f); // 高度放大为120%

                // 调整ROI的边界，使其放大为原始大小的120%
                roi.x0 = center_x - (mask_new_width >> 1);
                roi.y0 = center_y - (mask_new_height >> 1);
                roi.x1 = center_x + (mask_new_width >> 1);
                roi.y1 = center_y + (mask_new_height >> 1);

                checkAndCorrectBox(roi, padding_wh, padding_wh);
                // 裁剪人脸区域用于遮脸检测
                boxs.clear();
                boxs.push_back(roi);
                tensors.clear();
                tensors.push_back(crop_resize_patch);
                ret = crop_resize(affine_full_image, tensors, boxs, &crop_resize_param);

                uint8_t *gray_addr = crop_resize_patch.mudata<uint8_t>();
                cv::Mat gray_image(patch_wh, patch_wh, CV_8UC1, gray_addr);  // 创建 Mat 对象

                // 将人脸区域的灰度数据传递给模型
                for (int i = 0; i < patch_mem_size; ++i)
                    model_mask_input_addr[i * 4] = gray_addr[i];
                /*run mobile net*/
                model_mask->run();

                /*get output*/
                std::unique_ptr<const venus::Tensor> output_mask_ptr = model_mask->get_output(0);
                magik::venus::memcopy(mask_scores, (void *) output_mask_ptr.get()->mudata<float>(), 2 * sizeof(float));
                std::cout << "Mode output scores: " << mask_scores[0] << "," << mask_scores[1] << std::endl;
                softmax(mask_scores);
                maskVoteSystem.updatemaskVote(*mask_scores);
                mask_vote_score = maskVoteSystem.getCurrentVote();

//                std::ostringstream face_filename;
//                face_filename << "/opt/sd/data2/img/face_" << frame_counter << ".jpg";
//
//                // 保存人脸区域图像到 SD 卡
//                if (cv::imwrite(face_filename.str(), gray_image)) {
//                    std::cout << "Face image saved successfully to " << face_filename.str() << std::endl;
//                } else {
//                    std::cerr << "Failed to save face image" << std::endl;
//                }
                // 结束
//                if (mask_scores->x > 0.8f || mask_scores->y > 0.8f) {
//                    std::cout << "frame idx:" << frame_idx << " mask_score = " << mask_scores->x << ","
//                              << mask_scores->y
//                              << "," << (mask_scores->x > mask_scores->y ? "unmask" : "mask") << std::endl;
//                }

            }

        } else {
            std::cout << "no detectface" << std::endl;
            previous_largest_face_id = -1;
            if (best_face_box.track_id == 0) {
                {
                    std::lock_guard <std::mutex> lock(npu_data_mutex);
                    NPU_data.face_ROI = cv::Rect(0, 0, 0, 0);//960 -> 1080
                    NPU_data.chest_ROI = cv::Rect(0, 0, 0, 0);//960 -> 1080
                }
            }
            bug_flag = true;
            roi_rect = cv::Rect(0, 0, 0, 0);

        }


//        }

//        std::cout << "real_fps_NPU = " << real_fps_NPU << std::endl;
        int x = static_cast<int>(roi_nopad.x0);//npu的分辨率是960*540
        int y = static_cast<int>(roi_nopad.y0);
        int width = static_cast<int>(roi_nopad.x1 - roi_nopad.x0);
        int height = static_cast<int>(roi_nopad.y1 - roi_nopad.y0);//这里是按照大图算的坐标，得换算回去
        cv::Rect face_roi = rotateFaceBox(cv::Rect(x, y, width, height), rotation_angle, npu_size, padding_size);
        cv::Rect chest_roi = calculateChestBox(cv::Rect(x, y, width, height), rotation_angle, npu_size, padding_size);

        // 当你想写入或读取NPU_data时：
        {
            std::lock_guard <std::mutex> lock(npu_data_mutex);
            NPU_data.face_ROI = cv::Rect(face_roi.x * 2, face_roi.y * 2, face_roi.width * 2,
                                         face_roi.height * 2);//960 -> 1080
            NPU_data.chest_ROI = cv::Rect(chest_roi.x * 2, chest_roi.y * 2, chest_roi.width * 2,
                                          chest_roi.height * 2);//960 -> 1080
            NPU_data.face_id = previous_largest_face_id;
            NPU_data.vote_result = vote_score;
            NPU_data.vote_mask_result = mask_vote_score;
            NPU_data.scores = NPU_scores;
            NPU_data.sleep_flag = sleep_flag;
            NPU_data.bug_flag = bug_flag;
            NPU_data.frame_idx = frame_idx;
        }
    }

    sample_ivs_facedet_stop(chn_for_npu, facecap_interface);

    sample_ivs_facedet_exit(grp_num);

    ret = venus::venus_deinit();
    if (0 != ret) {
        fprintf(stderr,
                "venus deinit failed.\n");
        return
                ret;
    }

    return 0;
}


void createHanningWindowCustom(cv::Mat &hann_window, int length) {
    // 创建一个length x 1的列向量，注意这里是创建列向量
    hann_window.create(length, 1, CV_32F);

    // 使用汉宁窗的公式计算每个元素
    for (int i = 0; i < length; ++i) {
        hann_window.at<float>(i, 0) = 0.5 * (1 - std::cos(2 * M_PI * i / (length - 1)));
    }
}

static int thread_pre_proc() {
    /*set CPU affinity*/
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(0, &mask);
    if (sched_setaffinity(0, sizeof(mask), &mask) == -1) {
        printf("warning: could not set CPU affinity, continuing...\n");
    }

    prctl(PR_SET_NAME, "thread_pre_proc");
    printf("\nRAW start!");

    IMPISPGETRawiConfig frame_raw;
    memset(&frame_raw, 0, sizeof(frame_raw));
    frame_raw.raw_bit = 8;
    frame_raw.raw_height = raw_size.height;
    frame_raw.raw_width = raw_size.width;

    /*wait until algorithm is ready*/
    while (algorithm_init_done_flag == false)
        usleep(1000 * 1000);

    // bgr
    Data_of_bgr bgr_data;
    bgr_data.im_chest.create(algorithm_size, CV_8UC1);
    bgr_data.im_face.create(algorithm_size, CV_8UC3);
    uchar buffer[960 * 540 * 3]; // 输出图像尺寸
    cv::Rect face_roi(0, 0, 0, 0);
    cv::Rect chest_roi(0, 0, 0, 0);
    cv::Rect faceRoi_in_raw = cv::Rect(0, 0, 0, 0);
    cv::Rect chestRoi_in_raw = cv::Rect(0, 0, 0, 0);
    cv::Mat chest_temp(algorithm_size * 2, CV_8UC1);

    float votescore = -2;//意义不明的-2
    float vote_mask_score = -2;
    cv::Rect face_rect, chest_rect;

    //cal fps
    struct timeval last;
    struct timeval now;
    gettimeofday(&last, NULL);
    int frame_idx = 0;

    cv::Mat im_raw(raw_size, CV_8UC1);


    //inbed
    cv::Mat hann_h, hann_w;
    createHanningWindowCustom(hann_h, raw_size.height);  // hann_h 应为 frame_height x 1
    createHanningWindowCustom(hann_w, raw_size.width);   // hann_w 应为 1 x frame_width
    cv::Mat hanning_window, im_edge;
    cv::createHanningWindow(hanning_window, raw_size, CV_32F);
    cv::Mat weight_boarder = (1 - hann_h * hann_w.t());
    cv::Mat weight_center = (hann_h * hann_w.t());
    cv::pow(weight_boarder, 30, weight_boarder);
    cv::pow(weight_center, 30, weight_center);
    weight_boarder.convertTo(weight_boarder, CV_32F);
    weight_center.convertTo(weight_center, CV_32F);
    bool alarm_flag = true;
    cv::Mat
    gray, raw_temp(algorithm_size_full * 2, CV_8UC1);

    // reading
    while (run_flag.load(std::memory_order_acquire)) {

        // read video frame raw
        IMP_ISP_GetRaw(IMPVI_MAIN, &frame_raw);
        // 计时
//        double t1 = cv::getTickCount();
        im_raw = cv::Mat(raw_size, CV_8UC1, (void *) frame_raw.buf.vaddr);
//        auto start_time = std::chrono::high_resolution_clock::now();

////        if (alarm_flag) {
//            cv::resize(im_raw, raw_temp, algorithm_size_full * 2, cv::INTER_NEAREST);  // 偶现20+ms运行时间
////        } else {
//            raw2gray(raw_temp, raw_temp.rows, raw_temp.cols, buffer);
//            gray = cv::Mat(algorithm_size_full.height, algorithm_size_full.width, CV_8UC1, buffer);
//            gray.convertTo(gray, CV_32F);
//            if (template_img.empty()) {
//                template_img = gray.clone();
//            } else {
//                template_img = (1 - alpha) * template_img + alpha * gray;
//            }
//
//            cv::Mat d = cv::abs(gray - template_img);
//            cv::Mat d_boarder = d.mul(weight_boarder);
//            cv::Mat d_center = d.mul(weight_center);
//
//            std::vector<float> sort_vals;
//            d_boarder.reshape(0, 1).copyTo(sort_vals);
//
//            std::nth_element(sort_vals.begin(), sort_vals.begin() + topK, sort_vals.end(), std::greater<float>());
//            float qual_boarder = cv::mean(cv::Mat(sort_vals).rowRange(0, topK))[0];
//            float qual_center = cv::mean(d_center)[0];
//            qual = qual_boarder / (1 + qual_center);
//        }
//        alarm_flag = !alarm_flag;

        // **Step 1: 计算边框大小**
//        int border_size = std::min(im_raw.rows, im_raw.cols) * 0.05;  // 取 5% 作为边框
//
//        // **Step 2: 提取四周边框**
//        cv::Mat top_border = im_raw(cv::Rect(0, 0, im_raw.cols, border_size)).clone();  // 顶部
//        cv::Mat bottom_border = im_raw(cv::Rect(0, im_raw.rows - border_size, im_raw.cols, border_size)).clone();  // 底部
//        cv::Mat left_border = im_raw(cv::Rect(0, border_size, border_size, im_raw.rows - 2 * border_size)).clone();  // 左侧
//        cv::Mat right_border = im_raw(cv::Rect(im_raw.cols - border_size, border_size, border_size, im_raw.rows - 2 * border_size)).clone();  // 右侧
//
//        // **Step 3: 拼接成完整边框区域**
//        cv::Mat top_bottom, left_right, im_border;
//        cv::vconcat(top_border, bottom_border, top_bottom);  // 纵向拼接上下边框
//        cv::vconcat(left_border, right_border, left_right);  // 纵向拼接左右边框
//        cv::hconcat(top_bottom, left_right, im_border);  // 横向拼接左右边框，形成最终的边框图
//
//        // **Step 4: 仅对边框区域 resize**
//        cv::resize(im_border, raw_temp, algorithm_size_full * 2, cv::INTER_NEAREST);
//
//        raw2gray(raw_temp, raw_temp.rows, raw_temp.cols, buffer);
//        gray = cv::Mat(algorithm_size_full.height, algorithm_size_full.width, CV_8UC1, buffer);
//        gray.convertTo(gray, CV_32F);
//
//        if (template_img.empty()) {
//            template_img = gray.clone();
//        } else {
//            template_img = (1 - alpha) * template_img + alpha * gray;
//        }
//
//        cv::Mat d = cv::abs(gray - template_img);
//        cv::Mat d_boarder = d.mul(weight_boarder);
//        cv::Mat d_center = d.mul(weight_center);
//
//        std::vector<float> sort_vals;
//        d_boarder.reshape(0, 1).copyTo(sort_vals);
//
//        std::nth_element(sort_vals.begin(), sort_vals.begin() + topK, sort_vals.end(), std::greater<float>());
//        float qual_boarder = cv::mean(cv::Mat(sort_vals).rowRange(0, topK))[0];
//        float qual_center = cv::mean(d_center)[0];
//        qual = qual_boarder / (1 + qual_center);

        // 生成标签

//        int l = (qual > thr) ? 1 : 0;  // 如果质量超过阈值，标记为1（异常）
////        std::cout << "l = " << l << std::endl;
//
//        // std::cout<<"q = "<<qual<<std::endl;
//        if (in_bed_state == 3) {
//            if (!det_angle_flag.load(std::memory_order_acquire)) {
//                in_bed_state = 1;
//                std::cout << "初始状态：检测到人脸，初始化为在床" << std::endl;
//            }
//        }
//
//        if (previous_l == 1 && l == 0 && in_bed_state != 3) {
//            alarm_triggered = true;  // 标记报警已触发
//            // 如果检测到异常，触发报警并开始计数
//            face_count = 0;
//            no_face_count = 0;
//            alarm_frame_count = 0;   // 重置帧计数器
//            std::cout << "触发报警" << std::endl;
//        }
//        previous_l = l;
//
//        if (alarm_triggered) {
//            alarm_frame_count++;
//            if (!det_angle_flag.load(std::memory_order_acquire)) {
//                face_count++;
//            } else {
//                no_face_count++;
//            }
////            std::cout << "持续时间：" << alarm_frame_count << ",有人脸的数量: " << face_count << ",无人脸的数量: "
////                      << no_face_count << std::endl;
//
//            // 如果缓冲区已满，统计无人脸和有人脸的数量
//            if (alarm_frame_count >= 75) {
//                if (face_count > 35) {
//                    in_bed_state = 1;
//                    std::cout << "判断为在床" << std::endl;
//                } else {
//                    in_bed_state = 0;
//                    std::cout << "判断为不在床" << std::endl;
//                }
//
//                alarm_triggered = false;  // 停止报警
//                std::cout << "判断结束" << std::endl;
//
//            }
//        }

//        auto end_time = std::chrono::high_resolution_clock::now();
//        std::chrono::duration<double> duration = end_time - start_time;
        //std::cout << "代码执行时间: " << duration.count() << "秒" << std::endl;

        if (!det_angle_flag.load(std::memory_order_acquire)) {
            {
                //                std::lock_guard <std::mutex> lock(npu_raw_mutex);

                /*calculate fps*/
                gettimeofday(&now, NULL);
                float t_s = 1000000 * (now.tv_sec - last.tv_sec) + now.tv_usec - last.tv_usec;
                real_fps_read_raw = 1000000 / t_s;
                last = now;
                std::cout << "real_fps_read_raw = " << real_fps_read_raw << std::endl;

                frame_idx++;
                {
                    std::lock_guard <std::mutex> lock(npu_data_mutex);
                    face_roi = NPU_data.face_ROI;
                    chest_roi = NPU_data.chest_ROI;
                    votescore = NPU_data.vote_result;
                    vote_mask_score = NPU_data.vote_mask_result;
                    frame_idx = NPU_data.frame_idx;
                }

                // 根据人脸做处理
                if (!face_roi.empty()) {
                    face_rect = adjust_rect(face_rect, face_roi, raw_size);
                    chest_rect = adjust_rect(chest_rect, chest_roi, raw_size);
                    if (!face_rect.empty() && !chest_rect.empty()) {
                        bgr_data.raw_FPS = real_fps_algorithm;

                        bgr_data.frame_idx = frame_idx;
                        bgr_data.votescore = votescore;
                        bgr_data.vote_mask_score = vote_mask_score;
                        bgr_data.face = face_rect;
                        bgr_data.chest = chest_rect;

                        // 胸框
                        chestRoi_in_raw = chest_rect & raw_imageRect;
                        cv::Mat chest_raw = im_raw(chestRoi_in_raw);
                        cv::resize(chest_raw, chest_temp, algorithm_size * 2, cv::INTER_NEAREST);
                        raw2gray(chest_temp, chest_temp.rows, chest_temp.cols, bgr_data.im_chest.data);

                        // 脸框
                        faceRoi_in_raw = face_rect & raw_imageRect;
                        cv::Mat face_raw = im_raw(faceRoi_in_raw);
                        raw2bgr(face_raw, faceRoi_in_raw.height, faceRoi_in_raw.width, im_raw.cols,
                                buffer);  // 双指针避免拷贝
                        cv::Mat face_bgr = cv::Mat(face_raw.rows >> 1, face_raw.cols >> 1, CV_8UC3, buffer);
                        cv::resize(face_bgr, bgr_data.im_face, algorithm_size, cv::INTER_AREA);

                        bgr_data.exposure_time = 0;
                        video_buf_bgr.push_back(bgr_data.clone());//lock free!
                        cv_algorithm.notify_one();  // 通知消费者进线程
                    }
                } else {
                    face_rect = cv::Rect(0, 0, 0, 0);
                    chest_rect = cv::Rect(0, 0, 0, 0);
                }
                // 计时
//                double t2 = cv::getTickCount();
//                std::cout << "read time: " << (t2 - t1) / cv::getTickFrequency() * 1000 << " ms" << std::endl;
            }
        } else {
            video_buf_bgr.clear();
            usleep(20000); // 20  ms
        }
        /*  std::cout << "frame_idx = " << frame_idx << " FPS read_raw / pre_proc / algorithm / NPU = " << real_fps_read_raw << " / " << real_fps_pre_proc << " / " << real_fps_algorithm << " / "  << real_fps_NPU; */
//          std::cout << " buffersize RAW / BGR = " << video_buf_raw.size() << " / " << video_buf_bgr.size() << std::endl;
    }
    return 0;
}

static int thread_algorithm() {
    /*set CPU affinity*/
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(1, &mask); // Set affinity to cpu1
    if (sched_setaffinity(0, sizeof(mask), &mask) == -1) {
        printf("warning: could not set CPU affinity, continuing...\n");
    }

    prctl(PR_SET_NAME, "thread_algorithm");
    printf("\nDET start!");

    //plug
    IBABY_MsgBreathResp_V8 ibaby123;
    memset(&ibaby123, 0, sizeof(ibaby123));//没有这个会导致无法传输的bug

    uint pack_idx = 0;

    // parallelizaiton
    breath
    bre(algorithm_size, fps);
    pulse pul(algorithm_size, fps);

#ifndef APP
    socket_client video_client(PORT_of_video, "192.168.3.122");
#endif
    Data_of_bgr bgr_data;
//    LiveDetector detector;
    VoteSystem voteSystem;
    bgr_data.im_chest.create(algorithm_size, CV_8UC1);
    bgr_data.im_face.create(algorithm_size, CV_8UC3);
    cv::Rect face_roi = cv::Rect(0, 0, 0, 0);
    cv::Rect chest_roi = cv::Rect(0, 0, 0, 0);
    cv::Point2f scores;
    cv::Point2f pre_scores = cv::Point2f(1.0f, 0.0f);
    bool sleep_flag_alg;
    float vote_score;
    float face_id;
    float previous_face_id = -1.0f;  // 初始化为一个无效的ID
    float vote_mask_score;
    float det;
    bool bug_flag;
    int frame_idx;
    DataProcessor
    HRProcessor(fps * 10);
    DataProcessor
    RRProcessor(fps * 5);
//    DataProcessor
//    ACTProcessor(fps * 5);

    algorithm_init_done_flag.store(true, std::memory_order_release);


#ifdef LOG
    DataLogger logger("/mnt/sd/log/");
#endif // LOG   && NPU_data.bug_flag == false
    while (run_flag.load(std::memory_order_acquire)) {
        // check
        if (det_angle_flag.load(std::memory_order_acquire)) {  // 无人脸
            pul.reset();
            bre.reset();
            usleep(20000); // 20  ms
            IBABY_MsgBreathResp_V8 ibaby123 = {0};
            ibaby123.face_x = 1;
            ibaby123.face_y = 1;
            ibaby123.face_w = 1;
            ibaby123.face_h = 1;
            ibaby123.is_on_bed = static_cast<unsigned char>(in_bed_state);
            ibaby123.sequence_number = static_cast<unsigned int>(qual);
            ibaby123.buffer_size = static_cast<unsigned int> (alarm_frame_count);
            OnP2pWriteBreathe((uint8_t * ) & ibaby123, sizeof(ibaby123));
        } else {
            if (NPU_data.bug_flag == false) {
                std::unique_lock <std::mutex> lock(queue_mutex);
                cv_algorithm.wait(lock, [] { return !video_buf_bgr.empty(); });  // 仅在队列为空时等待

                // calculate FPS
                double t_begin = (double) cv::getTickCount();

                // read data from buffer
                do {
                    video_buf_bgr.pop_front(bgr_data);
                } while (video_buf_bgr.size() > 2);

                if (!det_angle_flag.load(std::memory_order_acquire)) {
                    face_id = NPU_data.face_id;
                    breath_info bi = bre.detect(bgr_data.im_chest);
                    //breath_info bi = breath_info();

                    pulse_info pi = pul.detect(bgr_data.im_face, algorithm_imageRect, night_flag);
                    //                pulse_info pi;

//                    ACTProcessor.addDataPoint(bi.activity_signal.back());
                    HRProcessor.addDataPoint(pi.heartrate);
                    RRProcessor.addDataPoint(bi.breath_rates.back());

                    face_roi = bgr_data.face;
                    chest_roi = bgr_data.chest;

                    vote_mask_score = bgr_data.vote_mask_score;
                    scores = NPU_data.scores;
                    sleep_flag_alg = NPU_data.sleep_flag;
                    frame_idx = bgr_data.frame_idx;

                    float skin_result = skin_detection_result; // 获取肤色检测结果

                    if (face_roi.empty())//这个没用了
                    {
                        memset(&ibaby123, 0, sizeof(ibaby123));
                    } else {

#ifdef APP
                        ibaby123.face_x = static_cast<float>(face_roi.x) * 0.667f;
                        ibaby123.face_y = static_cast<float>(face_roi.y) * 0.667f;
                        ibaby123.face_w = static_cast<float>(face_roi.width) * 0.667f;
                        ibaby123.face_h = static_cast<float>(face_roi.height) * 0.667f;
                        ibaby123.chest_x = static_cast<float>(chest_roi.x) * 0.667f;
                        ibaby123.chest_y = static_cast<float>(chest_roi.y) * 0.667f;
                        ibaby123.chest_w = static_cast<float>(chest_roi.width) * 0.667f;
                        ibaby123.chest_h = static_cast<float>(chest_roi.height) * 0.667f;

#else
                        ibaby123.face_x = static_cast<float>(face_roi.x);
                        ibaby123.face_y = static_cast<float>(face_roi.y);
                        ibaby123.face_w = static_cast<float>(face_roi.width);
                        ibaby123.face_h = static_cast<float>(face_roi.height);
#endif // APP

//                        if (face_id != previous_face_id) {
//                            detector.resetVote();  // 重置投票计数
//                            previous_face_id = face_id;  // 更新previous_face_id
//                            det = LIVE_LIVE;
//                        }
//                        //                    if (night_flag) {
//                        //                        det = 1; // 直接置为1
//                        //                    } else {
//                        //                    }
//                        detector.updateVote(bre.motion, pul.smoothed_ratio);
//                        float vote_live = detector.getCurrentVote();
//
//                        if (vote_live == -6.0f) {
//                            det = LIVE_NOT_LIVE;
////                            std::cout << "not live" << std::endl;
//                        } else if (vote_live == 2.0f) {
//                            det = LIVE_LIVE;
////                            std::cout << "live" << std::endl;
//                        }

//                        ibaby123.vote = det;
                        ibaby123.live = LIVE_LIVE;

                        if (vote_mask_score != -2) {
                            if (vote_mask_score > 0.02) {
                                ibaby123.occlusion = MASK_COVERED;
                            } else if (vote_mask_score < -0.02) {
                                ibaby123.occlusion = MASK_UNCOVERED;
                            }
                        }

                        if (!bi.breath_signal.empty()) {
                            ibaby123.bpm_value =
                                    int(bi.breath_rates.back()) == 0 ? int(bi.breath_rates.back()) : int(
                                            RRProcessor.calculateAverage());
                            ibaby123.activity = bi.activity_signal.back();
                            ibaby123.bpm_pp = bi.breath_signal.back();
                            if (sleep_flag_alg) {
                                if (scores != pre_scores) {
                                    // 找到 scores 中较大的那个数
                                    float max_score = std::max(scores.x, scores.y);

                                    if (max_score > 0.8f) {
                                        if (frame_idx % 18 == 0) {
                                            voteSystem.updateVote(scores, bi.activity_signal.back());
                                            vote_score = voteSystem.getCurrentVote();
                                            pre_scores = scores;  // 更新 pre_scores 为当前 scores
                                        }
                                    } else {
                                        if (frame_idx % 18 == 0) {
                                            voteSystem.updateAct(bi.activity_signal.back());
                                            vote_score = voteSystem.getCurrentVote();
                                        }
                                    }
                                }
                            } else {
                                if (frame_idx % 18 == 0) {
                                    voteSystem.updateAct(bi.activity_signal.back());
                                    vote_score = voteSystem.getCurrentVote();
                                }
                            }
                            ibaby123.avg_act = vote_score;
                            if (vote_score > 0.05) {
                                ibaby123.sleep_score = SLEEP_AWAKE;
                            } else if (vote_score < -0.05) {
                                ibaby123.sleep_score = SLEEP_ASLEEP;
                            }

                        } else {
                            ibaby123.bpm_pp = 0.0f;
                        }

                        if (pi.ppg_signal.size() == 150) {
                            //ibaby123.pul_value = pi.heartrate == 0 ? pi.heartrate : int(HRProcessor.calculateAverage());
                            ibaby123.pul_value = pi.heartrate;
                            memcpy(ibaby123.pul_pp, (float *) (pi.ppg_signal.data()), PPG_size * sizeof(float));
                        }
                    }

                    auto now = std::chrono::system_clock::now();
                    auto duration = now.time_since_epoch();
                    double timestamp2 = std::chrono::duration_cast<std::chrono::seconds>(duration).count();


                    ibaby123.timestamp = timestamp2;
                    //ibaby123.exposure_time =static_cast<unsigned short>(in_bed_state);
//                    ibaby123.exposure_time = bgr_data.exposure_time;
                    ibaby123.is_on_bed = static_cast<unsigned char>(in_bed_state);
                    ibaby123.sequence_number = static_cast<unsigned int>(qual);
                    ibaby123.buffer_size = static_cast<unsigned int> (alarm_frame_count);

                    ibaby123.fps = bgr_data.raw_FPS;
                    //ibaby123.buffer_size = static_cast<unsigned int>(video_buf_bgr.size());
                    //ibaby123.sequence_number = static_cast<unsigned int>(pack_idx++);
                    // ibaby123.exposure_time = static_cast<unsigned short>(bgr_data.exposure_time);
                    unsigned char major = 25;
                    unsigned char minor = 3;
                    unsigned char patch = 30;
                    unsigned char build = 1;
                    // 打包版本号
                    unsigned int packed_version = pack_version(major, minor, patch, build);
                    ibaby123.version = packed_version;
#ifdef LOG
                    FrameData frame_data(ibaby123.bpm_value, ibaby123.pul_value, ibaby123.activity, ibaby123.sleep_score, ibaby123.is_on_bed);
                    logger.accumulateAndProcessFrameData(frame_data);
                    NotifyOverFile(logger.getAndClearProcessedFiles());
#endif
                } else {
                    memset(&ibaby123, 0, sizeof(ibaby123));
                }

#ifndef APP
                data_to_pc.frame_idx = bgr_data.frame_idx;

                memcpy(data_to_pc.im_bgr, bgr_data.im_face.data, bgr_length);
                memcpy(&(data_to_pc.data_pack), &ibaby123, sizeof(ibaby123));
                video_client.send_data((char *) (&data_to_pc), sizeof(data_to_pc));
#else
                OnP2pWriteBreathe((uint8_t * ) & ibaby123, sizeof(ibaby123));
#endif

                // calculate FPS
                double t_end = (double) cv::getTickCount();
                double t_s = (t_end - t_begin) / cv::getTickFrequency();
                real_fps_algorithm = 1 / t_s;
                //            std::cout << "time:  " << t_s * 1000 << " ms" << std::endl;
            } else {
                usleep(20000); // 20  ms
                IBABY_MsgBreathResp_V8 ibaby123 = {0};
                OnP2pWriteBreathe((uint8_t * ) & ibaby123, sizeof(ibaby123));
            }
        }
    }
#ifndef APP
    video_client.socket_close();
#endif
    return 0;

}

int main(int argc, char *argv[]) {
    run_flag = true;

    int ret = 0;
    uint fps_num = fps, fps_den = 1;

    /* Step.1 System init */
    ret = sample_system_init();
    if (ret < 0) {
        IMP_LOG_ERR(TAG, "IMP_System_Init() failed\n");
        return -1;
    }

    IMP_ISP_Tuning_SetSensorFPS(IMPVI_MAIN, &fps_num, &fps_den);

    /* Step.2 FrameSource init */
    IMPFSChnAttr fs_chn_attr;
    memset(&fs_chn_attr, 0, sizeof(IMPFSChnAttr));
    fs_chn_attr.pixFmt = PIX_FMT_NV12;

    fs_chn_attr.outFrmRateNum = fps_num;
    fs_chn_attr.outFrmRateDen = fps_den;

    fs_chn_attr.nrVBs = 3;//buffer里只有一张图 可以保证每张图地址不变 现在是3张了 不重要 图一乐
    fs_chn_attr.type = FS_PHY_CHANNEL;

    fs_chn_attr.crop.enable = 0;//没用
    fs_chn_attr.crop.top = 0;
    fs_chn_attr.crop.left = 0;
    fs_chn_attr.crop.width = raw_size.width;
    fs_chn_attr.crop.height = raw_size.height;

    fs_chn_attr.scaler.enable = 1;
    fs_chn_attr.scaler.outwidth = npu_size.width;
    fs_chn_attr.scaler.outheight = npu_size.height;

    fs_chn_attr.picWidth = npu_size.width;
    fs_chn_attr.picHeight = npu_size.height;

    //ret = sample_framesource_init(chn_for_npu, &fs_chn_attr);
//    ret = sample_framesource_init(0, &fs_chn_attr);
//    ret = sample_framesource_init(1, &fs_chn_attr);
    ret = sample_framesource_init(chn_for_npu, &fs_chn_attr);
    if (ret < 0) {
        IMP_LOG_ERR(TAG, "FrameSource init failed\n");
        return -1;
    }

    //ret = sample_framesource_streamon(chn_for_npu);
//    ret = sample_framesource_streamon(0);
//    ret = sample_framesource_streamon(1);
    ret = sample_framesource_streamon(chn_for_npu);
    if (ret < 0) {
        IMP_LOG_ERR(TAG, "ImpStreamOn failed\n");
        return -1;
    }

    /* Now start threads */
    // 启动一个新线程来处理客户端连接和消息
    /* std::thread server_thread([&server]() {
         server.run();
         });
     server_thread.detach();*/


    IMP_ISP_EnableTuning();//允许调整曝光

    std::thread FACE(thread_NPU);
    std::thread PROC(thread_pre_proc);
    thread_algorithm();

    ret = sample_framesource_streamoff(chn_for_npu);
    if (ret < 0) {
        IMP_LOG_ERR(TAG, "FrameSource StreamOff failed\n");
        return -1;
    }

    ret = sample_framesource_exit(chn_for_npu);
    if (ret < 0) {
        IMP_LOG_ERR(TAG, "FrameSource(%d) exit failed\n", chn_for_npu);
        return -1;
    }

    ret = sample_system_exit();
    if (ret < 0) {
        IMP_LOG_ERR(TAG, "sample_system_exit() failed\n");
        return -1;
    }

    return 0;
}

/*使用APP时会调用下面的*/
#pragma mark - plugin

const char *GetPluginInfo() {
    return "Breath";
}

int GetPluginVer() {
    return 10000;
}

void OnPluginUnInit() {

}

typedef enum {
    IBABY_IOTYPE_REQ_BREATHE_CLOSE = 0x0152D,
    IBABY_IOTYPE_REQ_BREATHE_OPEN_V2 = 0x0a042,
    IBABY_IOTYPE_REQ_BREATHE_ON = 0x0a043,
    IBABY_IOTYPE_REQ_BREATHE_OFF = 0x0a044,

    IBABY_IOTYPE_REQ_BREATHE_night = 0xFFFF1,
    IBABY_IOTYPE_REQ_BREATHE_day = 0xFFFF0,
} IBABY_ENUM_MSGTYPE;

int OnBreatheCmd(int cmd) {
    if (cmd == IBABY_IOTYPE_REQ_BREATHE_OPEN_V2) {
    }
/*上面是开APP，下面是关APP*/
    else if (cmd == IBABY_IOTYPE_REQ_BREATHE_CLOSE) {
        //run_flag = false;
    } else if (cmd == IBABY_IOTYPE_REQ_BREATHE_day) {
        night_flag = false;
//        openHCG(false);
        std::cout << "DayLight" << std::endl;
    } else if (cmd == IBABY_IOTYPE_REQ_BREATHE_night) {
        night_flag = true;
//        openHCG(true);
        std::cout << "Night mode" << std::endl;
    }
    return 0;
}

FpOnP2pWriteBreathe fpOnP2pWriteBreathe = 0;
FpOnFileNotity fpOnFileNotity;

void OnP2pWriteBreathe(uint8_t *data, int len) {
    if (fpOnP2pWriteBreathe)
        fpOnP2pWriteBreathe(-1, data, len);

//    printf("P2pw %u\n", fpOnP2pWriteBreathe);
}

void NotifyOverFile(std::vector <std::string> tmp) {
    if (!tmp.empty()) {
        for (const auto &name: tmp) {
            fpOnFileNotity(name.c_str());
            std::cout << "***************************** file name = " << name << "*****************************"
                      << std::endl;
        }
    }
}

extern "C"
{
int __attribute__((visibility("default"))) OnPluginInit(PluginInfo *plugin) {
    run_flag = true;
    algorithm_init_done_flag = false;

    IMP_ISP_EnableTuning();//允许调整曝光

    /*开所有线程*/
    std::thread *FACE = new std::thread(&thread_NPU);
    std::thread *PROC = new std::thread(&thread_pre_proc);
    std::thread *DETE = new std::thread(&thread_algorithm);

    //  printf("--------\n");
    plugin->fpGetPluginInfo = GetPluginInfo;
    plugin->fpGetPluginVer = GetPluginVer;
    plugin->fpOnBreatheCmd = OnBreatheCmd;
    fpOnP2pWriteBreathe = plugin->fpOnP2pWriteBreathe;
    fpOnFileNotity = plugin->fpOnFileNotity;
    plugin->fpOnPluginUnInit = OnPluginUnInit;
    //
    return 1;
}
}
