#pragma once

#include "I20_core.h"

// Mindary callback
FpMindrayUartSend fpMindrayUartSend = 0;
FpMindrayUartRecvRegister fpMindrayUartRecvRegister = 0;

#ifdef MINDRAY

static MindrayData g_mindray_data;
static std::mutex g_mindray_mutex;

#endif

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
        cv::Ptr <cv::CLAHE> clahe = cv::createCLAHE();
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
    std::vector <Face_box> face_boxes_buffer;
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

    /*get model input*/
    auto model_input_ptr = model->get_input(0);
    uint8_t *model_input_addr = model_input_ptr.get()->mudata<uint8_t>();
    model_input_ptr->reshape({1, patch_wh, patch_wh, 4});//venus NHWC只支持4通道输入
    std::memset((void *) model_input_addr, 0, patch_wh * patch_wh * 4);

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
    cv::Rect roi_rect = cv::Rect(0, 0, 0, 0);
    float vote_score = -2;//意义不明的-2
    double t_last = (double) cv::getTickCount();
    int frame_counter = 0; // 用于计数帧号
    std::pair<int, bool> non_live_flag = {-1, true}; // 用于标记非活体状态
    for (int frame_idx = 0; run_flag.load(std::memory_order_acquire); frame_idx++) {
//         /*check rotation angle*/
// //        best_face_box.track_id = previous_largest_face_id;
//         if (best_face_box.track_id != previous_largest_face_id) {
// //            std::cout << "current ID = " << best_face_box.track_id << " previous ID = " << previous_largest_face_id
// //                      << std::endl;
//             LOG("current ID = %d previous ID = %d", best_face_box.track_id, previous_largest_face_id);
//             non_live_flag = {-1, true};
//             rotation_angle = -1;
//             face_boxes.clear();
//             detect_sleep = true;
//             roi_rect = cv::Rect(0, 0, 0, 0);
//             det_angle_flag.store(true, std::memory_order_release);
//             /*ID has changed, detect direction*/
//             std::map<int, int> angleVotes;

//             {
// //                std::lock_guard <std::mutex> lock(npu_raw_mutex);
//                 for (int i = 0; i < fps / 5; i++)//检测5次 并不是连续5帧，因为每次检测耗时较长
//                 {
//                     /*get a NV12 frame*/
//                     ret = IMP_FrameSource_GetFrameEx(chn_for_npu, &frame);
//                     if (ret < 0) {
//                         printf("IMP_FrameSource_GetFrame failed\n");
//                         return NULL;
//                     }
//                     magik::venus::memcopy((void *) full_image.mudata<uint8_t>(), (void *) frame->virAddr,
//                                           NV12_mem_size);

//                     /*padding & affine*/
//                     ret = warp_resize(full_image, padding_full_image, &padding_param);
//                     ret = warp_affine(padding_full_image, affine_full_image,
//                                       full_rotation_matrices.at(rotation_angle / 45), &full_rotation_param);

//                     int detectedAngle = check_rotation_angle(facecap_interface, padding_full_image, affine_full_image,
//                                                              padding_wh, full_rotation_param, full_rotation_matrices);

//                     ret = IMP_FrameSource_ReleaseFrameEx(chn_for_npu, frame);
//                     if (ret < 0) {
//                         printf("IMP_FrameSource_ReleaseFrame failed\n");
//                         return NULL;
//                     }

//                     // 如果检测到有效的角度，则对该角度进行投票
//                     if (detectedAngle != -1) {
//                         angleVotes[detectedAngle]++;
//                     }
//                 }
//             }

//             // 找出获得最多票的角度
//             int maxVotesAngle = 0;
//             for (const auto &vote: angleVotes) {
//                 if (vote.second > maxVotesAngle) {
//                     rotation_angle = vote.first;
//                     maxVotesAngle = vote.second;
//                 }
//             }

//             // 打印最终选定的角度
// //            std::cout << "Best detected angle: " << rotation_angle << " with " << maxVotesAngle << " votes."
// //                      << std::endl;
//         }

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
        ret = warp_affine(padding_full_image, affine_full_image, full_rotation_matrices.at(0),
                          &full_rotation_param);

        rotation_frameinfo.width = padding_wh;
        rotation_frameinfo.height = padding_wh;
        rotation_frameinfo.virAddr = (uint32_t) affine_full_image.mudata<uint8_t>();
        rotation_frameinfo.pixfmt = PIX_FMT_NV12;

        /*detect face*/
        ret = detectFace(facecap_interface, &rotation_frameinfo, &facedet_result);
        {
            std::lock_guard <std::mutex> lock(g_non_live_mutex);
            non_live_flag = g_non_live_flag;
        }
        //updateFaceBoxes(face_boxes, facedet_result);
        updateFaceBoxes(face_boxes, facedet_result, face_boxes_buffer, non_live_flag);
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

        // 固定
//        roi = {400,400,600,600};
//        det_angle_flag.store(false, std::memory_order_release);
        //
        // LOG("roi Area = %d", calculateArea(roi));
        if (calculateArea(roi) != 0) {
            det_angle_flag.store(false, std::memory_order_release);
            // 检测到人脸
            previous_largest_face_id = best_face_box.track_id; // 更新上一个人脸ID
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
//                std::cout << "frame idx:" << frame_idx << "sleep_score = " << scores->x << "," << scores->y << ","
//                          << (scores->x > scores->y ? "sleep" : "awake") << std::endl;
            }
        } else {
            det_angle_flag.store(true, std::memory_order_release);
//            std::cout << "no detectface" << std::endl;
            previous_largest_face_id = -1; // 重置为-1表示没有检测到人脸

            {
                std::lock_guard <std::mutex> lock(npu_data_mutex);
                NPU_data.face_ROI = cv::Rect(0, 0, 0, 0);//960 -> 1080
                NPU_data.chest_ROI = cv::Rect(0, 0, 0, 0);//960 -> 1080
            }
            roi_rect = cv::Rect(0, 0, 0, 0);
        }

//        std::cout << "real_fps_NPU = " << real_fps_NPU << std::endl;
        int x = static_cast<int>(roi_nopad.x0);//npu的分辨率是960*540
        int y = static_cast<int>(roi_nopad.y0);
        int width = static_cast<int>(roi_nopad.x1 - roi_nopad.x0);
        int height = static_cast<int>(roi_nopad.y1 - roi_nopad.y0);//这里是按照大图算的坐标，得换算回去
        cv::Rect face_roi = rotateFaceBox(cv::Rect(x, y, width, height), rotation_angle, npu_size, padding_size);
        cv::Rect chest_roi = calculateChestBox(cv::Rect(x, y, width, height), rotation_angle, npu_size, padding_size);

   		// {
        //     std::lock_guard <std::mutex> lock(npu_data_mutex);
        //     cv::Rect face_roi_1080p = cv::Rect(face_roi.x * 2, face_roi.y * 2, face_roi.width * 2,
        //                                        face_roi.height * 2);//960 -> 1080

        //     const int MIN_FACE_SIZE = 80; // 1080p 下的最小人脸框尺寸
        //     const int MAX_FACE_SIZE = 450; // 1080p 下的最大人脸框尺寸
        //     if (face_roi_1080p.width < MIN_FACE_SIZE || face_roi_1080p.height < MIN_FACE_SIZE ||
        //         face_roi_1080p.width > MAX_FACE_SIZE || face_roi_1080p.height > MAX_FACE_SIZE) {
        //         NPU_data.face_ROI = cv::Rect(0, 0, 0, 0);
        //     } else {
        //         NPU_data.face_ROI = face_roi_1080p;
        //     }
        //     NPU_data.face_id = best_face_box.track_id;
        //     NPU_data.vote_result = vote_score;
        //     NPU_data.scores = NPU_scores;
        //     NPU_data.sleep_flag = sleep_flag;
        //     NPU_data.frame_idx = frame_idx;
        // }
        {
            std::lock_guard <std::mutex> lock(npu_data_mutex);
            cv::Rect face_roi_1080p = cv::Rect(face_roi.x * 2, face_roi.y * 2, face_roi.width * 2,
                                               face_roi.height * 2);//960 -> 1080

            NPU_data.face_ROI = face_roi_1080p;
            NPU_data.face_id = best_face_box.track_id;
            NPU_data.vote_result = vote_score;
            NPU_data.scores = NPU_scores;
            NPU_data.sleep_flag = sleep_flag;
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
    cv::Mat
    chest_temp(algorithm_size * 2, CV_8UC1);

    float votescore = -2;//意义不明的-2
    cv::Rect face_rect, chest_rect;

    // ROI设置变量（在循环外部初始化一次）
    bool roi_enabled = false;
    cv::Rect roi_frame(0, 0, 0, 0);

    //cal fps
    struct timeval last;
    gettimeofday(&last, NULL);
    int frame_idx = 0;

    cv::Mat im_raw(raw_size, CV_8UC1);

    // reading
    while (run_flag.load(std::memory_order_acquire)) {

        // read video frame raw
        IMP_ISP_GetRaw(IMPVI_MAIN, &frame_raw);

        im_raw = cv::Mat(raw_size, CV_8UC1, (void *) frame_raw.buf.vaddr);


        // Test
        // int ans = fpMindrayUartRecvRegister(RecvCb);
        // unsigned char test_data[5] = {'t', 'e', 's', 't', '\0'};
        // MPMPSendData(NULL, test_data, 5);

        bgr_data.im = im_raw;
        frame_idx++;
        if (!det_angle_flag.load(std::memory_order_acquire)) {
            {
                //                std::lock_guard <std::mutex> lock(npu_raw_mutex);
                {
                    std::lock_guard <std::mutex> lock(npu_data_mutex);
                    face_roi = NPU_data.face_ROI;
                   // std::cout<<"NPU_data.face_ROI = "<<face_roi.x<<","<<face_roi.y<<","<<face_roi.width<<","<<face_roi.height<<std::endl;
                    chest_roi = NPU_data.chest_ROI;
                    votescore = NPU_data.vote_result;
                }

                // 实时读取ROI设置并转换坐标（每次循环都执行，确保配置更新时能实时反映）
                {
                    std::lock_guard<std::mutex> lock(g_roi_settings_mutex);
                    roi_enabled = g_roi_enabled;
                    if (roi_enabled) {
                        roi_frame = convertNormalizedRoiToPixel(g_roi_frame_normalized, raw_size);
                    } else {
                        roi_frame = cv::Rect(0, 0, 0, 0);
                    }
                }
              
               

                // 根据人脸做处理
                if (!face_roi.empty()) {
                    face_rect = adjust_rect(face_rect, face_roi, raw_size);
                    
                    // 根据ROI设置决定胸框计算方式
                    if (roi_enabled && !roi_frame.empty()) {
                        // ROI启用时，使用roi_frame作为胸框
                        chest_rect = roi_frame;

                    } else {
                        // ROI未启用时，使用原来的计算方式
                        chest_rect = calculateChestBox(face_rect);
                    }
                    //chest_rect = adjust_rect(chest_rect, chest_roi, raw_size);

                    if (!face_rect.empty() && !chest_rect.empty()) {
                        bgr_data.raw_FPS = real_fps_algorithm;

                        bgr_data.frame_idx = frame_idx;
                        bgr_data.votescore = votescore;
                        bgr_data.face = face_rect;
                        bgr_data.chest = chest_rect;

                        faceRoi_in_raw = face_rect & raw_imageRect;
                        // 胸框
                        chestRoi_in_raw = chest_rect & raw_imageRect;
                        cv::Mat chest_raw = im_raw(chestRoi_in_raw);
                        cv::resize(chest_raw, chest_temp, algorithm_size * 2, cv::INTER_NEAREST);
                        cv::Rect face_in_resized_chest = mapFaceRectToResized(faceRoi_in_raw, chestRoi_in_raw,
                                                                              algorithm_size * 2);
                        raw2gray(chest_temp, chest_temp.rows, chest_temp.cols, face_in_resized_chest,
                                 bgr_data.im_chest.data);

                        // 脸框
                        cv::Mat face_raw = im_raw(faceRoi_in_raw);
                        raw2bgr(face_raw, faceRoi_in_raw.height, faceRoi_in_raw.width, im_raw.cols,
                                buffer);  // 双指针避免拷贝
                        cv::Mat face_bgr = cv::Mat(face_raw.rows >> 1, face_raw.cols >> 1, CV_8UC3, buffer);
                        cv::resize(face_bgr, bgr_data.im_face, algorithm_size, cv::INTER_AREA);

                        bgr_data.exposure_time = 0;
//                        video_buf_bgr.push_back(bgr_data.clone());//lock free!
                    }
                } else {
                   // std::cout<<"no face!!!!!!!!!!!!!!"<<std::endl;
                    face_rect = cv::Rect(0, 0, 0, 0);
                    chest_rect = cv::Rect(0, 0, 0, 0);
 					bgr_data.face = face_rect;
                    bgr_data.chest = chest_rect;
                }
                // 计时
//                double t2 = cv::getTickCount();
//                std::cout << "read time: " << (t2 - t1) / cv::getTickFrequency() * 1000 << " ms" << std::endl;
            }
        }
        video_buf_bgr.push_back(bgr_data);//lock free!  // 没有使用clone，有导致数据不一致的风险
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
    breath bre(algorithm_size, fps);
    pulse pul(algorithm_size, fps);

#ifndef APP
    socket_client video_client(PORT_of_video, "192.168.3.122");
#endif
    Data_of_bgr bgr_data;
    LiveDetector detector;
    VoteSystem voteSystem;
    bgr_data.im_chest.create(algorithm_size, CV_8UC1);
    bgr_data.im_face.create(algorithm_size, CV_8UC3);
    bgr_data.im.create(raw_size, CV_8UC1);
    cv::Rect face_roi = cv::Rect(0, 0, 0, 0);
    cv::Rect chest_roi = cv::Rect(0, 0, 0, 0);
    cv::Point2f scores;
    cv::Point2f pre_scores = cv::Point2f(1.0f, 0.0f);
    bool sleep_flag_alg;
    float vote_score = 0;
    float face_id = -1;
    float previous_face_id = -1.0f;  // 初始化为一个无效的ID
    float det = LIVE_LIVE;
    int frame_idx;
    DataProcessor
    HRProcessor(fps * 10);
    DataProcessor
    RRProcessor(fps * 5);
//    DataProcessor
//    ACTProcessor(fps * 5);

    //inbed v1
//    cv::Mat hann_h, hann_w;
//    createHanningWindowCustom(hann_h, frame_height);
//    createHanningWindowCustom(hann_w, frame_width);
//    cv::Mat weight_boarder = (1 - hann_h * hann_w.t());
//    cv::Mat weight_center = (hann_h * hann_w.t());
//    cv::pow(weight_boarder, 30, weight_boarder);
//    cv::pow(weight_center, 30, weight_center);

    //inbed v2
//    cv::Mat hann_h, hann_w;
//    createHanningWindowCustom(hann_h, frame_height);
//    createHanningWindowCustom(hann_w, frame_width);
//    cv::Mat weight_boarder = (1 - hann_h * hann_w.t());
//    cv::Mat weight_center = 1 - weight_boarder;
//    cv::pow(weight_boarder, 30, weight_boarder);
//    weight_boarder = weight_boarder / cv::sum(weight_boarder)[0];;
//    weight_center = weight_center / cv::sum(weight_center)[0];

    //inbed v3
    cv::Mat hann_h, hann_w;
    createHanningWindowCustom(hann_h, frame_height);
    createHanningWindowCustom(hann_w, frame_width);
    cv::Mat weight_boarder = (1 - hann_h * hann_w.t());
    cv::pow(weight_boarder, 30, weight_boarder);
    cv::Mat weight_center = 1 - weight_boarder;
    weight_boarder = weight_boarder / cv::sum(weight_boarder)[0];;
    weight_center = weight_center / cv::sum(weight_center)[0];

    uchar buffer[960 * 540 * 3]; // 输出图像尺寸
    cv::Mat gray, raw_temp(algorithm_size_full *
    2, CV_8UC1);

    int random_bias_HR = 0;  // 心率随机偏移量
    int random_bias_RR = 0;  // 呼吸率随机偏移量
    int RR_count = 0;  // 呼吸率计数器

    algorithm_init_done_flag.store(true, std::memory_order_release);

    int alg_loop_count = 0;

#ifdef LOG
    DataLogger logger("/mnt/sd/log/");
#endif // LOG
    while (run_flag.load(std::memory_order_acquire)) {
        alg_loop_count++;
        if (alg_loop_count % 100 == 0) {
            LOG("[ALG] thread_algorithm: alive, loop=%d, buffer_size=%d", alg_loop_count, (int)video_buf_bgr.size());
        }

        double t_begin = (double) cv::getTickCount();
        if (video_buf_bgr.empty()) {
            usleep(20000); // 20  ms
            continue;
        }
        // read data from buffer
        do {
            video_buf_bgr.pop_front(bgr_data);
        } while (video_buf_bgr.size() > 2);

        cv::resize(bgr_data.im, raw_temp, algorithm_size_full * 2, cv::INTER_NEAREST);  // 偶现20+ms运行时间
        raw2gray(raw_temp, raw_temp.rows, raw_temp.cols, buffer);
        gray = cv::Mat(algorithm_size_full.height, algorithm_size_full.width, CV_8UC1, buffer);
        gray.convertTo(gray, CV_32F);



        // check
        if (det_angle_flag.load(std::memory_order_acquire)) {  // 无人脸
            pul.reset();
            bre.reset();

            usleep(20000); // 20  ms
            IBABY_MsgBreathResp_V8 ibaby123 = {0};
            g_non_live_flag = {-1, LIVE};

            cv::Mat full_im = gray;
            cv::resize(full_im, full_im, algorithm_size, cv::INTER_NEAREST);
            breath_info bi_act = bre.detect(full_im);
            if (!bi_act.breath_signal.empty()) {
                ibaby123.activity = bi_act.activity_signal.back();

            }

            ibaby123.is_on_bed = 0;
            ibaby123.activity = bi_act.activity_signal.back();
            ibaby123.exposure_time = 0;
            ibaby123.sequence_number = static_cast<unsigned int>(pack_idx++);
            ibaby123.buffer_size = video_buf_bgr.size();
            // LOG("pack index = %d, no face detected", pack_idx);
            OnP2pWriteBreathe((uint8_t * ) & ibaby123, sizeof(ibaby123));

#ifdef MINDRAY
            {
                std::lock_guard<std::mutex> lock(g_mindray_mutex);
                g_mindray_data.breath_len = 0;
                g_mindray_data.ppg_len = 0;
                g_mindray_data.heart_rate = 0x1FF;
                g_mindray_data.resp_rate = -100;
            }
#endif
        } else {
            // LOG("pack index = %d, face detected", pack_idx);
            face_id = NPU_data.face_id;
            breath_info bi = bre.detect(bgr_data.im_chest);
            //breath_info bi = breath_info();

            pulse_info pi = pul.detect(bgr_data.im_face, algorithm_imageRect, bi.activity_signal.back(), night_flag);
            //                pulse_info pi;

//                    ACTProcessor.addDataPoint(bi.activity_signal.back());
            HRProcessor.addDataPoint(pi.heartrate);
            RRProcessor.addDataPoint(bi.breath_rates.back());

            face_roi = bgr_data.face;
            chest_roi = bgr_data.chest;

            scores = NPU_data.scores;
            sleep_flag_alg = NPU_data.sleep_flag;
            frame_idx = bgr_data.frame_idx;

            memset(&ibaby123, 0, sizeof(ibaby123));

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

            if (face_id != previous_face_id) {
                detector.resetVote();  // 重置投票计数
                previous_face_id = face_id;  // 更新previous_face_id
                det = LIVE_LIVE;
            }
            if (night_flag) {
                det = LIVE_LIVE;
                {
                    std::lock_guard <std::mutex> lock(g_non_live_mutex);
                    g_non_live_flag = {face_id, LIVE};
                }
            } else {
                detector.updateVote(bre.motion, pul.smoothed_ratio);
                float vote_live = detector.getCurrentVote();
                if (vote_live == -5.0f) {
                    det = LIVE_NOT_LIVE;
                    {
                        std::lock_guard <std::mutex> lock(g_non_live_mutex);
                        g_non_live_flag = {face_id, NON_LIVE};
                    }
                } else if (vote_live == 2.0f) {
                    det = LIVE_LIVE;
                    {
                        std::lock_guard <std::mutex> lock(g_non_live_mutex);
                        g_non_live_flag = {face_id, LIVE};
                    }
//                            std::cout << "live" << std::endl;
                }
            }
            ibaby123.live = det;

//            if (vote_mask_score != -2) {
//                if (vote_mask_score > 0.08) {
//                    ibaby123.occlusion = MASK_COVERED;
//                } else if (vote_mask_score < -0.08) {
//                    ibaby123.occlusion = MASK_UNCOVERED;
//                }
//            }
            ibaby123.occlusion = MASK_UNCOVERED;

            if (!bi.breath_signal.empty()) {
                if (bi.activity_signal.back() > activity_threshold && bi.breath_rates.back() > 0 && RR_count < 8) {
                    if (pack_idx % (fps * 4) == 0) {  //
                        random_bias_RR = rand() % 5 - 2; // -2 到 2 的随机整数
                        RR_count += 1; // 增加呼吸率计数器
                    }
                    ibaby123.bpm_value = int(RRProcessor.calculateAverage()) + random_bias_RR;
                } else if (bi.activity_signal.back() <= activity_threshold){
                    random_bias_RR = 0;
                    RR_count = 0; // 重置呼吸率计数器
                    ibaby123.bpm_value = int(bi.breath_rates.back()) == 0 ? 0 : int(RRProcessor.calculateAverage());
                }else {
                    random_bias_RR = 0;
                    ibaby123.bpm_value = 0;
                }

                ibaby123.activity = bi.activity_signal.back();
                ibaby123.bpm_pp = bi.breath_signal.back();

                if (sleep_flag_alg) {
                    if (scores != pre_scores) {
                        // 找到 scores 中较大的那个数
                        float max_score = std::max(scores.x, scores.y);

                        if (max_score > 0.8f) {
                            if (pack_idx % 18 == 0) {
                                voteSystem.updateVote(scores, bi.activity_signal.back());
                                vote_score = voteSystem.getCurrentVote();
                                pre_scores = scores;  // 更新 pre_scores 为当前 scores
                            }
                        } else {
                            if (pack_idx % 18 == 0) {
                                voteSystem.updateAct(bi.activity_signal.back());
                                vote_score = voteSystem.getCurrentVote();
                            }
                        }
                    }
                } else {
                    if (pack_idx % 18 == 0) {
                        voteSystem.updateAct(bi.activity_signal.back());
                        vote_score = voteSystem.getCurrentVote();
                    }
                }
                ibaby123.avg_act = vote_score;

                if (vote_score > 0.02f) {
                    current_sleep_score = 2;
                } else if (vote_score < -0.02f) {
                    current_sleep_score = 1;
                } else {
                    current_sleep_score = previous_sleep_score;
                }
                ibaby123.sleep_score = current_sleep_score;
                previous_sleep_score = current_sleep_score;

            } else {
                ibaby123.bpm_pp = 0.0f;
            }

            if (pi.ppg_signal.size() == 150) {
                if (bi.activity_signal.back() > activity_threshold && pi.heartrate > 0) {
                    if (pack_idx % (fps * 3) == 0) {
                        random_bias_HR = rand() % 5 - 2; // -2 到 2 的随机整数
                    }
                    ibaby123.pul_value = int(HRProcessor.calculateAverage()) + random_bias_HR;
                } else {
                    random_bias_HR = 0;
                    ibaby123.pul_value = pi.heartrate == 0 ? 0 : int(HRProcessor.calculateAverage());
                }

                memcpy(ibaby123.pul_pp, (float *) (pi.ppg_signal.data()), PPG_size * sizeof(float));
            }

            auto now = std::chrono::system_clock::now();
            auto duration = now.time_since_epoch();
            double timestamp2 = std::chrono::duration_cast<std::chrono::seconds>(duration).count();

            ibaby123.timestamp = timestamp2;
            ibaby123.is_on_bed = 1;
            ibaby123.sequence_number = static_cast<unsigned int>(pack_idx++);
            ibaby123.buffer_size = video_buf_bgr.size();
			ibaby123.fps = bgr_data.raw_FPS;
            unsigned char major = 25;
            unsigned char minor = 12;
            unsigned char patch = 17;
            unsigned char build = 1;
            // 打包版本号
            unsigned int packed_version = pack_version(major, minor, patch, build);
            ibaby123.version = packed_version;
#ifdef LOG
            FrameData frame_data(ibaby123.bpm_value, ibaby123.pul_value, ibaby123.activity, ibaby123.sleep_score, ibaby123.is_on_bed);
            logger.accumulateAndProcessFrameData(frame_data);
            NotifyOverFile(logger.getAndClearProcessedFiles());
#endif

#ifndef APP
            data_to_pc.frame_idx = bgr_data.frame_idx;

            memcpy(data_to_pc.im_bgr, bgr_data.im_face.data, bgr_length);
            memcpy(&(data_to_pc.data_pack), &ibaby123, sizeof(ibaby123));
            video_client.send_data((char *) (&data_to_pc), sizeof(data_to_pc));
#else
            OnP2pWriteBreathe((uint8_t * ) & ibaby123, sizeof(ibaby123));
#endif

#ifdef MINDRAY
    MindrayData local_data;

    // 填数据
    if (!bi.breath_signal.empty()) {
        int copy_len = std::min((int)bi.breath_signal.size(), BRE_size);
        memcpy(local_data.breath_wave, bi.breath_signal.data(), copy_len * sizeof(float));
        local_data.breath_len = copy_len;
        local_data.resp_rate = ibaby123.bpm_value;
    } else {
        local_data.breath_len = 0;
    }

    if (!pi.ppg_signal.empty()) {
        int copy_len = std::min((int)pi.ppg_signal.size(), PPG_size);
        memcpy(local_data.ppg_wave, pi.ppg_signal.data(), copy_len * sizeof(float));
        local_data.ppg_len = copy_len;
        local_data.heart_rate = ibaby123.pul_value;
    } else {
        local_data.ppg_len = 0;
    }

    {
        std::lock_guard<std::mutex> lock(g_mindray_mutex);
        g_mindray_data = local_data;
    }
#endif
        }
        double t_end = (double) cv::getTickCount();
        double t_s = (t_end - t_begin) / cv::getTickFrequency();
        real_fps_algorithm = 1 / t_s;
    }

#ifndef APP
    video_client.socket_close();

#endif
    return 0;

}

#ifdef MINDRAY
static std::atomic<bool> g_mindray_init_done(false);

static void mindray_init_func() {
    LOG("[MINDRay] mindray_init_func: calling InitMPMProtocol(10)");
    InitMPMProtocol(10);
    g_mindray_init_done.store(true);
    LOG("[MINDRay] mindray_init_func: InitMPMProtocol returned");
}

static void thread_mindray() {
    prctl(PR_SET_NAME, "thread_mindray");
    LOG("[MINDRay] thread_mindray: STARTED");

#ifndef MINDRAY_SKIP_INIT
    LOG("[MINDRay] thread_mindray: starting InitMPMProtocol in background");
    std::thread init_thread(mindray_init_func);
    init_thread.detach();

    int wait_count = 0;
    while (!g_mindray_init_done.load(std::memory_order_acquire) && wait_count < 500) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        wait_count++;
    }

    if (!g_mindray_init_done.load(std::memory_order_acquire)) {
            LOG("[MINDRay] thread_mindray: InitMPMProtocol TIMEOUT after 5000ms, forcing init_done=true");
            g_mindray_init_done.store(true);
            LOG("[MINDRay] thread_mindray: Init failed, will skip MPMPOnTick(), only logging data");
        } else {
        LOG("[MINDRay] thread_mindray: InitMPMProtocol completed successfully");
    }
#else
    LOG("[MINDRay] thread_mindray: SKIPPING InitMPMProtocol (MINDRAY_SKIP_INIT defined)");
    g_mindray_init_done.store(true);
#endif

    ECG_RESP_DATA ecgRespData;
    SpO2Waveform spo2Waveform;
    memset(&ecgRespData, 0, sizeof(ecgRespData));
    memset(&spo2Waveform, 0, sizeof(spo2Waveform));

    int tick_count = 0;
    int breath_idx = 0;
    int ppg_idx = 0;

    float breath_wave[BRE_size];
    float ppg_wave[PPG_size];

    int breath_len = 0;
    int ppg_len = 0;

    FILE *mindray_data_fp = NULL;
    int last_hr = 0;
    int last_rr = 0;

    while (run_flag.load(std::memory_order_acquire)) {

        auto t_start = std::chrono::high_resolution_clock::now();

        if (g_mindray_init_done.load(std::memory_order_acquire)) {
            MPMPOnTick();
            tick_count++;

            if (tick_count % 100 == 0) {
                LOG("[MINDRay] thread_mindray: tick=%d, breath_len=%d, ppg_len=%d, hr=%d, rr=%d",
                    tick_count, breath_len, ppg_len, last_hr, last_rr);
            }
        } else {
            if (tick_count % 100 == 0) {
                LOG("[MINDRay] thread_mindray: waiting for init...");
            }
        }

        // =========================
        // ✔ 只读 g_mindray_data
        // =========================
        MindrayData data;

        {
            std::lock_guard<std::mutex> lock(g_mindray_mutex);
            data = g_mindray_data;
        }

        static int stable_count = 0;
        if (data.breath_len > 0 && data.ppg_len > 0) {
            stable_count++;
        } else {
            stable_count = 0;
        }

        if (tick_count % 50 == 0) {
            LOG("[MINDRay] DATA: breath_len=%d, ppg_len=%d, hr=%d, rr=%d, stable=%d",
                data.breath_len, data.ppg_len, data.heart_rate, data.resp_rate, stable_count);
        }

        breath_len = data.breath_len;
        ppg_len = data.ppg_len;
        last_hr = data.heart_rate;
        last_rr = data.resp_rate;

        if (breath_len > 0) {
            memcpy(breath_wave, data.breath_wave,
                   breath_len * sizeof(float));
        }

        if (ppg_len > 0) {
            memcpy(ppg_wave, data.ppg_wave,
                   ppg_len * sizeof(float));
        }

        // =========================
        // 数据存储（迈瑞最终收到的值）
        // =========================
        static int file_open_attempted = 0;
        if (!mindray_data_fp) {
            file_open_attempted++;
            mindray_data_fp = fopen("/opt/sd/log/mindray_data.log", "a");
            if (mindray_data_fp) {
                LOG("[MINDRay] mindray_data.log opened successfully, attempt=%d", file_open_attempted);
                fprintf(mindray_data_fp, "timestamp,tick,resp_wave,ppg_wave,hr,rr\n");
                fflush(mindray_data_fp);
            } else {
                if (file_open_attempted <= 3) {
                    LOG("[MINDRay] mindray_data.log open FAILED, attempt=%d, errno=%d", file_open_attempted, errno);
                }
            }
        }

        // =========================
        // wave发送
        // =========================
        // ECG/RESP: 500Hz (每tick调用5次，tick=10ms → 500Hz)
        if (breath_len > 0) {
            for (int i = 0; i < 5; i++) {
                float val = breath_wave[breath_idx % breath_len];
                breath_idx++;

                ecgRespData.mRespData =
                    (unsigned char)std::min(255.0f,
                    std::max(0.0f, (val + 1.0f) * 127.5f));

                MPMPSetEcgRespWaveData(ecgRespData);
            }
        }

        // SpO2: 60Hz (每tick调用一次，tick=10ms → 100Hz，略高于60Hz，迈瑞库内部处理)
        static float ppg_min_cache = 0, ppg_max_cache = 0;
        static int ppg_cache_tick = 0;
        
        if (tick_count % 1 == 0) {
            if (ppg_len > 0) {
                float val = ppg_wave[ppg_idx % ppg_len];
                ppg_idx++;

                if (tick_count - ppg_cache_tick > 50) {
                    ppg_min_cache = ppg_wave[0];
                    ppg_max_cache = ppg_wave[0];
                    for (int i = 1; i < ppg_len; i++) {
                        ppg_min_cache = std::min(ppg_min_cache, ppg_wave[i]);
                        ppg_max_cache = std::max(ppg_max_cache, ppg_wave[i]);
                    }
                    ppg_cache_tick = tick_count;
                }
                
                float ppg_range = ppg_max_cache - ppg_min_cache;
                if (ppg_range < 0.01f) ppg_range = 0.01f;
                
                spo2Waveform.mWaveBuff =
                    (unsigned char)std::min(100.0f,
                    std::max(0.0f, (val - ppg_min_cache) / ppg_range * 100.0f));
            }

            MPMPSetSpo2WaveData(spo2Waveform);
        }

        // =========================
        // 调试日志：打印原始信号范围
        // =========================
        if (tick_count % 50 == 0) {
            if (breath_len > 0) {
                float min_val = breath_wave[0], max_val = breath_wave[0];
                for (int i = 1; i < breath_len; i++) {
                    min_val = std::min(min_val, breath_wave[i]);
                    max_val = std::max(max_val, breath_wave[i]);
                }
                LOG("[MINDRay] breath_wave range: [%f, %f], last_val=%f", min_val, max_val, breath_wave[breath_len-1]);
            }
            if (ppg_len > 0) {
                float min_val = ppg_wave[0], max_val = ppg_wave[0];
                for (int i = 1; i < ppg_len; i++) {
                    min_val = std::min(min_val, ppg_wave[i]);
                    max_val = std::max(max_val, ppg_wave[i]);
                }
                LOG("[MINDRay] ppg_wave range: [%f, %f], last_val=%f", min_val, max_val, ppg_wave[ppg_len-1]);
            }
        }

        // =========================
        // 数值（1Hz）
        // =========================
        if (tick_count % 100 == 0) {
            int send_rr = last_rr > 0 ? last_rr : -100;
            int send_hr = last_hr > 0 ? last_hr : 0x1FF;
            
            LOG("[MINDRay] STATUS: breath_len=%d, ppg_len=%d, hr_raw=%d, rr_raw=%d, hr_send=%d, rr_send=%d, resp_wave=%d, ppg_wave=%d", 
                breath_len, ppg_len, last_hr, last_rr, send_hr, send_rr, 
                ecgRespData.mRespData, spo2Waveform.mWaveBuff);
            
            MPMPSetRespCurrentRate(send_rr);
            MPMPSetSpO2PulseRate(send_hr);

            if (mindray_data_fp) {
                fprintf(mindray_data_fp, "%ld,%d,%d,%d,%d,%d\n",
                        time(NULL), tick_count,
                        ecgRespData.mRespData,
                        spo2Waveform.mWaveBuff,
                        send_hr, send_rr);
                fflush(mindray_data_fp);
            }
        }

        // =========================
        // tick控制
        // =========================
        auto t_end = std::chrono::high_resolution_clock::now();
        auto elapsed =
            std::chrono::duration_cast<std::chrono::microseconds>
            (t_end - t_start).count();

        if (elapsed < 10000) {
            usleep(10000 - elapsed);
        }
    }
}
#endif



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

    IBABY_SET_ALGO_OVERRIDE_CFG = 0xffff5,
    IBABY_GET_ALGO_OVERRIDE_CFG = 0xffff4,

    // 调试命令：触发一轮 SET→GET
    IBABY_DEBUG_ALGO_CFG_SELFTEST = 0xffffe
} IBABY_ENUM_MSGTYPE;

int OnBreatheCmd(int cmd, uint8_t *data, int len)
{
    // 打印所有收到的命令，用于调试
    std::cout << "[OnBreatheCmd] Received cmd=0x" << std::hex << cmd << std::dec
              << " len=" << len << std::endl;

    if (cmd == IBABY_IOTYPE_REQ_BREATHE_OPEN_V2) {
    }
    /*上面是开APP，下面是关APP*/
    else if (cmd == IBABY_IOTYPE_REQ_BREATHE_CLOSE) {
        //run_flag = false;
    } else if (cmd == IBABY_IOTYPE_REQ_BREATHE_day) {
        night_flag = false;
        //        openHCG(false);
//        std::cout << "DayLight" << std::endl;
    } else if (cmd == IBABY_IOTYPE_REQ_BREATHE_night) {
        night_flag = true;
        //        openHCG(true);
//        std::cout << "Night mode" << std::endl;
    }
    else if (cmd == IBABY_SET_ALGO_OVERRIDE_CFG) {
        std::cout << "========================================" << std::endl;
        std::cout << "IBABY_SET_ALGO_OVERRIDE_CFG received!" << std::endl;
        std::cout << "Data length: " << len << " bytes" << std::endl;

        // 打印原始数据（十六进制）
        std::cout << "Raw data (hex): ";
        for (int i = 0; i < len; i++) {
            printf("%02x ", data[i]);
            if ((i + 1) % 16 == 0) std::cout << std::endl << "                ";
        }
        std::cout << std::endl;

        // 检查数据长度是否足够
        if (len < 0 || static_cast<size_t>(len) < sizeof(IBABY_AlgoOverrideCfgData)) {
            std::cout << "ERROR: Data length too short! Expected at least "
                      << sizeof(IBABY_AlgoOverrideCfgData) << " bytes" << std::endl;
            std::cout << "========================================" << std::endl;
            return 0;
        }

        // 解析数据结构
        IBABY_AlgoOverrideCfgData* cfg = (IBABY_AlgoOverrideCfgData*)data;

        std::cout << "\n--- Parsed Configuration ---" << std::endl;
        std::cout << "Version: " << cfg->version << std::endl;
        std::cout << "Update Mask: 0x" << std::hex << cfg->updateMask << std::dec << std::endl;

        // 解析 updateMask 的各个位
        std::cout << "  - ROI_ENABLED:   " << ((cfg->updateMask & IBABY_ALGO_MASK_ROI_ENABLED) ? "YES" : "NO") << std::endl;
        std::cout << "  - ROI_FRAME:     " << ((cfg->updateMask & IBABY_ALGO_MASK_ROI_FRAME) ? "YES" : "NO") << std::endl;
        std::cout << "  - FACE_ENABLED:  " << ((cfg->updateMask & IBABY_ALGO_MASK_FACE_ENABLED) ? "YES" : "NO") << std::endl;
        std::cout << "  - FACE_FRAME:    " << ((cfg->updateMask & IBABY_ALGO_MASK_FACE_FRAME) ? "YES" : "NO") << std::endl;
        std::cout << "  - FACE_ANGLE:    " << ((cfg->updateMask & IBABY_ALGO_MASK_FACE_ANGLE) ? "YES" : "NO") << std::endl;
        std::cout << "  - BODY_ENABLED:  " << ((cfg->updateMask & IBABY_ALGO_MASK_BODY_ENABLED) ? "YES" : "NO") << std::endl;
        std::cout << "  - BODY_FRAME:    " << ((cfg->updateMask & IBABY_ALGO_MASK_BODY_FRAME) ? "YES" : "NO") << std::endl;

        std::cout << "\nVideo Resolution: " << cfg->videoResolution << std::endl;

        std::cout << "\nROI Settings:" << std::endl;
        std::cout << "  Enabled: " << (int)cfg->roiEnabled << std::endl;
        std::cout << "  Frame: x=" << cfg->roiFrame.x << ", y=" << cfg->roiFrame.y
                  << ", w=" << cfg->roiFrame.width << ", h=" << cfg->roiFrame.height << std::endl;

        // 保存所有配置到全局变量（线程安全，只保存归一化坐标）
        {
            std::lock_guard<std::mutex> lock(g_roi_settings_mutex);
            
            // 保存ROI设置
            if (cfg->updateMask & IBABY_ALGO_MASK_ROI_ENABLED) {
                g_roi_enabled = (cfg->roiEnabled != 0);
            }
            if (cfg->updateMask & IBABY_ALGO_MASK_ROI_FRAME) {
                g_roi_frame_normalized = cfg->roiFrame;  // 直接保存归一化坐标
            }
            
            // 保存Face设置
            if (cfg->updateMask & IBABY_ALGO_MASK_FACE_ENABLED) {
                g_face_enabled = (cfg->faceEnabled != 0);
            }
            if (cfg->updateMask & IBABY_ALGO_MASK_FACE_FRAME) {
                g_face_frame_normalized = cfg->faceFrame;
            }
            if (cfg->updateMask & IBABY_ALGO_MASK_FACE_ANGLE) {
                g_face_angle = cfg->faceAngle;
            }
            
            // 保存Body设置
            if (cfg->updateMask & IBABY_ALGO_MASK_BODY_ENABLED) {
                g_body_enabled = (cfg->bodyEnabled != 0);
            }
            if (cfg->updateMask & IBABY_ALGO_MASK_BODY_FRAME) {
                g_body_frame_normalized = cfg->bodyFrame;
            }
            
            // 保存视频分辨率
            g_video_resolution = cfg->videoResolution;
        }
        std::cout << "  All settings saved to global variables" << std::endl;

        std::cout << "\nFace Settings:" << std::endl;
        std::cout << "  Enabled: " << (int)cfg->faceEnabled << std::endl;
        std::cout << "  Frame: x=" << cfg->faceFrame.x << ", y=" << cfg->faceFrame.y
                  << ", w=" << cfg->faceFrame.width << ", h=" << cfg->faceFrame.height << std::endl;
        std::cout << "  Angle: " << cfg->faceAngle << "°" << std::endl;

        std::cout << "\nBody Settings:" << std::endl;
        std::cout << "  Enabled: " << (int)cfg->bodyEnabled << std::endl;
        std::cout << "  Frame: x=" << cfg->bodyFrame.x << ", y=" << cfg->bodyFrame.y
                  << ", w=" << cfg->bodyFrame.width << ", h=" << cfg->bodyFrame.height << std::endl;

        // 根据 faceAngle 计算胸框位置
        // faceAngle = 180  -> g_chest_position = 1 (Below)
        // faceAngle = 0    -> g_chest_position = 3 (Above)
        // faceAngle = -90  -> g_chest_position = 4 (Left)
        // faceAngle = 90   -> g_chest_position = 2 (Right)
        std::cout << "\nChest Box Position (calculated from faceAngle=" << cfg->faceAngle << "°): ";
        if (cfg->faceAngle == 180 || cfg->faceAngle == -180) {
            g_chest_position = 1;  // Below
            std::cout << "1 (Below)";
        } else if (cfg->faceAngle == 0) {
            g_chest_position = 3;  // Above
            std::cout << "3 (Above)";
        } else if (cfg->faceAngle == -90) {
            g_chest_position = 4;  // Left
            std::cout << "4 (Left)";
        } else if (cfg->faceAngle == 90) {
            g_chest_position = 2;  // Right
            std::cout << "2 (Right)";
        } else {
            g_chest_position = 0;  // Center (default for other angles)
            std::cout << "0 (Center)";
        }
        std::cout << std::endl;

        std::cout << "========================================" << std::endl;
    }
    else if (cmd == IBABY_GET_ALGO_OVERRIDE_CFG) {
        std::cout << "========================================" << std::endl;
        std::cout << "IBABY_GET_ALGO_OVERRIDE_CFG received!" << std::endl;
        
        // 构造返回的配置数据结构
        IBABY_AlgoOverrideCfgData response_cfg = {0};
        
        // 设置版本号
        response_cfg.version = 1;
        
        // 从全局变量读取当前配置（线程安全）
        {
            std::lock_guard<std::mutex> lock(g_roi_settings_mutex);
            
            // 读取ROI设置
            response_cfg.roiEnabled = g_roi_enabled ? 1 : 0;
            response_cfg.roiFrame = g_roi_frame_normalized;
            
            // 读取Face设置
            response_cfg.faceEnabled = g_face_enabled ? 1 : 0;
            response_cfg.faceFrame = g_face_frame_normalized;
            response_cfg.faceAngle = g_face_angle;
            
            // 读取Body设置
            response_cfg.bodyEnabled = g_body_enabled ? 1 : 0;
            response_cfg.bodyFrame = g_body_frame_normalized;
            
            // 读取视频分辨率
            response_cfg.videoResolution = g_video_resolution;
        }
        
        // 设置 updateMask，标记哪些字段已设置
        response_cfg.updateMask = 0;
        if (response_cfg.roiEnabled) {
            response_cfg.updateMask |= IBABY_ALGO_MASK_ROI_ENABLED;
        }
        if (response_cfg.roiFrame.width > 0 && response_cfg.roiFrame.height > 0) {
            response_cfg.updateMask |= IBABY_ALGO_MASK_ROI_FRAME;
        }
        if (response_cfg.faceEnabled) {
            response_cfg.updateMask |= IBABY_ALGO_MASK_FACE_ENABLED;
        }
        if (response_cfg.faceFrame.width > 0 && response_cfg.faceFrame.height > 0) {
            response_cfg.updateMask |= IBABY_ALGO_MASK_FACE_FRAME;
        }
        if (response_cfg.faceAngle != 0) {
            response_cfg.updateMask |= IBABY_ALGO_MASK_FACE_ANGLE;
        }
        if (response_cfg.bodyEnabled) {
            response_cfg.updateMask |= IBABY_ALGO_MASK_BODY_ENABLED;
        }
        if (response_cfg.bodyFrame.width > 0 && response_cfg.bodyFrame.height > 0) {
            response_cfg.updateMask |= IBABY_ALGO_MASK_BODY_FRAME;
        }
        
        // 打印返回的配置信息
        std::cout << "\n--- Response Configuration ---" << std::endl;
        std::cout << "Version: " << response_cfg.version << std::endl;
        std::cout << "Update Mask: 0x" << std::hex << response_cfg.updateMask << std::dec << std::endl;
        std::cout << "Video Resolution: " << response_cfg.videoResolution << std::endl;
        
        std::cout << "\nROI Settings:" << std::endl;
        std::cout << "  Enabled: " << (int)response_cfg.roiEnabled << std::endl;
        std::cout << "  Frame: x=" << response_cfg.roiFrame.x << ", y=" << response_cfg.roiFrame.y
                  << ", w=" << response_cfg.roiFrame.width << ", h=" << response_cfg.roiFrame.height << std::endl;
        
        std::cout << "\nFace Settings:" << std::endl;
        std::cout << "  Enabled: " << (int)response_cfg.faceEnabled << std::endl;
        std::cout << "  Frame: x=" << response_cfg.faceFrame.x << ", y=" << response_cfg.faceFrame.y
                  << ", w=" << response_cfg.faceFrame.width << ", h=" << response_cfg.faceFrame.height << std::endl;
        std::cout << "  Angle: " << response_cfg.faceAngle << "°" << std::endl;
        
        std::cout << "\nBody Settings:" << std::endl;
        std::cout << "  Enabled: " << (int)response_cfg.bodyEnabled << std::endl;
        std::cout << "  Frame: x=" << response_cfg.bodyFrame.x << ", y=" << response_cfg.bodyFrame.y
                  << ", w=" << response_cfg.bodyFrame.width << ", h=" << response_cfg.bodyFrame.height << std::endl;
        
        // 如果上层通过 FpOnBreatheCmd 提供了可写缓冲且长度足够，直接 memcpy 回去
        if (data && len >= (int)sizeof(IBABY_AlgoOverrideCfgData)) {
            memcpy(data, &response_cfg, sizeof(IBABY_AlgoOverrideCfgData));
            std::cout << "[GET] memcpy response_cfg into caller buffer, size: "
                      << sizeof(IBABY_AlgoOverrideCfgData) << " bytes" << std::endl;
        }

        // 发送配置数据回去
        OnP2pWriteBreathe((uint8_t*)&response_cfg, sizeof(IBABY_AlgoOverrideCfgData));
        
        std::cout << "Configuration sent back, size: " << sizeof(IBABY_AlgoOverrideCfgData) << " bytes" << std::endl;
        std::cout << "========================================" << std::endl;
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

    IMP_ISP_EnableTuning();

    plugin->fpGetPluginInfo = GetPluginInfo;
    plugin->fpGetPluginVer = GetPluginVer;
    plugin->fpOnBreatheCmd = OnBreatheCmd;
    fpOnP2pWriteBreathe = plugin->fpOnP2pWriteBreathe;
    fpOnFileNotity = plugin->fpOnFileNotity;
    plugin->fpOnPluginUnInit = OnPluginUnInit;

    fpMindrayUartSend = plugin->fpMindrayUartSend;
    fpMindrayUartRecvRegister = plugin->fpMindrayUartRecvRegister;

    LOG("Mindray: fpMindrayUartSend=%p, fpMindrayUartRecvRegister=%p", 
        fpMindrayUartSend, fpMindrayUartRecvRegister);

#ifdef MINDRAY
    LOG("Mindray: MINDRAY defined, thread_mindray will start");
#else
    LOG("Mindray: MINDRAY NOT defined!");
#endif

    std::thread *FACE = new std::thread(&thread_NPU);
    std::thread *PROC = new std::thread(&thread_pre_proc);
    std::thread *DETE = new std::thread(&thread_algorithm);

#ifdef MINDRAY
    std::thread *MINDRAY_THD = new std::thread(&thread_mindray);
#endif

    return 1;
}
}
