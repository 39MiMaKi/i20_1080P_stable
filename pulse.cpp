#include "pulse.h"

pulse::pulse(const cv::Size &frame_size, const int &fps) {
    param.fps = fps;
    param.frame_size = frame_size;
    param.win_len = fps * 3; // 3 sec//4sec
    param.rate_len = fps * 10; // 10 sec;
    param.live_len = fps * 5;
    param.heartrate_buffer_len = fps * 15;
    param.heartrate_thresh_len = fps * 5;
    gen_bbox(frame_size.width, frame_size.height, bbox);
//    hann = create_hann(param.rate_len);
}

pulse_info pulse::detect(const cv::Mat &rgb, const cv::Rect &faceroi, const float activity, const bool &night_flag) {
    pulse_info pi;

    // generate spatial mean
    cv::Mat rgb_triplet = gen_color_triplet(rgb, bbox);

    // generate temporal traces
    concatenate(rgb_triplet, rgb_trace, param.win_len);

    // process
    if (rgb_trace.cols == param.win_len) {
//        cv::Mat rgb_trace_sel;
        cv::Mat ppg_bgr;

        if (bbox.size() > 0) {
//            cv::Mat mean_trace = cv::Mat::zeros(1, rgb_trace.cols, CV_32FC1);
            cv::Mat trace = extract_ppg(rgb_trace, night_flag);
            cv::Mat ppg_trace_bgr = trace;

            cv::Mat snr_bgr;
            cv::Mat max_spec = gen_snr(ppg_trace_bgr, snr_bgr);
            cv::Mat sort_idx_max_spec, sort_idx_snr;
//            cv::sortIdx(max_spec, sort_idx_max_spec, cv::SORT_DESCENDING + cv::SORT_EVERY_COLUMN);

//            bbox_topK_bgr.clear();

            std::vector<int> valid_indices; // 用于存储满足条件的索引
            /********************Liveness Detection********************************/
            cv::sortIdx(snr_bgr, sort_idx_snr, cv::SORT_DESCENDING + cv::SORT_EVERY_COLUMN);
            for (int i = 0; i < snr_bgr.rows; ++i) {
                // 判断每行的第一个元素是否大于信噪比阈值
                if (snr_bgr.at<float>(i, 0) > param.snr_threshold) {
                    valid_indices.push_back(i); // 如果满足条件，保存当前索引
                }
            }

            int num_valid_boxes = valid_indices.size(); // 获取满足条件的索引个数
            // 计算有效框的比例（有效框数 / 总框数）
            float ratio = static_cast<float>(num_valid_boxes) / bbox.size();
//            std::cout << "ratio:  " << ratio << std::endl;

            ratio_trace.push_back(ratio); // 将当前的有效比例添加到跟踪列表
            // 如果跟踪列表长度超过设定值，则移除最早的一个比例
            if (ratio_trace.size() > param.live_len) {
                ratio_trace.erase(ratio_trace.begin());
            }

            // 计算跟踪列表中的比例的平均值作为平滑后的比例
            smoothed_ratio = std::accumulate(ratio_trace.begin(), ratio_trace.end(), 0.0f) / ratio_trace.size();
//            std::cout << "smoothed_ratio:  " << smoothed_ratio << std::endl;
            /**************************************************************************/
//            if (num_valid_boxes < sort_idx_max_spec.rows) {
//                cv::Mat ppg_sel_bgr;
//                //int min_box = std::min(param.select_topK, num_valid_boxes);
//                if (num_valid_boxes < 10) {
//                    for (int i = 0; i < param.select_topK; i++) {
//                        ppg_sel_bgr.push_back(ppg_trace_bgr.row(sort_idx_max_spec.at<int>(i, 0)));
////                        bbox_topK_bgr.push_back(bbox.at(sort_idx_max_spec.at<int>(i, 0))); // 将对应的边界框添加到 box_sel
//                    }
//                } else {
//                    for (int i = 0; i < num_valid_boxes; ++i) {
//                        ppg_sel_bgr.push_back(ppg_trace_bgr.row(valid_indices[i]));
//
////                        bbox_topK_bgr.push_back(bbox.at(valid_indices[i]));
//                    }
//                }
//                cv::reduce(ppg_sel_bgr, ppg_bgr, 0, cv::REDUCE_AVG);
//            } else {
//                cv::reduce(ppg_trace_bgr, ppg_bgr, 0, cv::REDUCE_AVG);
//            }
            cv::reduce(ppg_trace_bgr, ppg_bgr, 0, cv::REDUCE_AVG);
            // normalize
            cv::Scalar avg, stddev;
            cv::meanStdDev(ppg_bgr, avg, stddev);
            ppg_bgr = (ppg_bgr - avg[0]) / (1e-5f + stddev[0]);
        } else {
            ppg_bgr = cv::Mat::zeros(1, rgb_trace.cols, CV_32FC1);
        }

        // overlap add
        overlap_add(ppg_bgr, PPG_bgr, param.rate_len);

        // calculate HR and Q
        calc_heartrate(PPG_bgr, pi.heartrate, activity);

        if (global_HR == 0) {
            global_HR = pi.heartrate; // HR is given by histogram output
        } else {
            global_HR = (int) (param.alpha * global_HR +
                               (1 - param.alpha) * pi.heartrate); // HR is given by histogram output
        }
        setAdaptiveBandpass(global_HR, smoothed_ratio);

        pi.ppg_signal = (std::vector < float > )(PPG_bgr.reshape(1, 1));
    }
    return pi;
}

void pulse::concatenate(const cv::Mat &val, cv::Mat &trace, int &len) {
    if (val.empty()) return; // 检查输入是否为空

    if (trace.empty()) {
        val.copyTo(trace); // 初始化trace
    } else {
        if (trace.cols < len) {
            cv::hconcat(trace, val, trace); // 拼接新的列
        } else {
            // 如果trace已经有足够的列数，使用预分配的临时矩阵来避免频繁分配内存
            static cv::Mat temp(trace.rows, len, trace.type()); // 静态变量，预分配内存
            trace.colRange(1, trace.cols).copyTo(temp.colRange(0, len - 1)); // 左移数据
            val.copyTo(temp.col(len - 1)); // 添加新列
            temp.copyTo(trace); // 更新trace
        }
    }
}

cv::Mat pulse::gen_snr(const cv::Mat &trace) {
    cv::Mat fft, fft_mag;
    cv::Mat tmp[2] = {trace, cv::Mat::zeros(trace.size(), trace.type())};
    cv::merge(tmp, 2, fft);

    mxu::Mat mxu_fft(fft);
    mxu::_InputArray in_fft(mxu_fft);
    mxu::Mat output_fft;  // 创建输出矩阵
    mxu::_OutputArray out_fft(output_fft);
    mxu::dft(in_fft, out_fft, mxu::DFT_SCALE + mxu::DFT_COMPLEX_OUTPUT + mxu::DFT_ROWS);
    mxu::Mat o_fft = out_fft.getMat();
    fft = o_fft.toCvMat();
    //cv::dft(fft, fft, cv::DFT_SCALE + cv::DFT_COMPLEX_OUTPUT + cv::DFT_ROWS);

    cv::split(fft.colRange(0, floor(fft.cols / 2) - 1), tmp);
    cv::magnitude(tmp[0], tmp[1], fft_mag);

    cv::Mat spec_sum, spec_max, spec_res;
    cv::reduce(fft_mag, spec_sum, 1, cv::REDUCE_SUM);
    cv::reduce(fft_mag, spec_max, 1, cv::REDUCE_MAX);

//    cv::subtract(spec_sum, spec_max, spec_res);
//
//    cv::Mat snr;
//    cv::divide(spec_max, spec_res + 1e-3, snr);

    return spec_max;
}

cv::Mat pulse::gen_snr(const cv::Mat &trace, cv::Mat &snr) {
    cv::Mat fft, fft_mag;
    cv::Mat tmp[2] = {trace, cv::Mat::zeros(trace.size(), trace.type())};
    cv::merge(tmp, 2, fft);

    mxu::Mat mxu_fft(fft);
    mxu::_InputArray in_fft(mxu_fft);
    mxu::Mat output_fft;  // 创建输出矩阵
    mxu::_OutputArray out_fft(output_fft);
    mxu::dft(in_fft, out_fft, mxu::DFT_SCALE + mxu::DFT_COMPLEX_OUTPUT + mxu::DFT_ROWS);
    mxu::Mat o_fft = out_fft.getMat();
    fft = o_fft.toCvMat();
    //cv::dft(fft, fft, cv::DFT_SCALE + cv::DFT_COMPLEX_OUTPUT + cv::DFT_ROWS);

    cv::split(fft.colRange(0, floor(fft.cols / 2) - 1), tmp);
    cv::magnitude(tmp[0], tmp[1], fft_mag);

    cv::Mat spec_sum, spec_max, spec_res;
    cv::reduce(fft_mag, spec_sum, 1, cv::REDUCE_SUM);
    cv::reduce(fft_mag, spec_max, 1, cv::REDUCE_MAX);

    cv::subtract(spec_sum, spec_max, spec_res);
    cv::divide(spec_max, spec_res + 1e-3, snr);

    return spec_max;
}

cv::Mat pulse::create_hann(int &win_len) {
    cv::Mat hann = cv::Mat(1, win_len, CV_32FC1);

    for (int i = 0; i < win_len; i++) {
        hann.at<float>(0, i) = 0.5 * (1 - cos((float) 2 * 3.14159265358979323846f * i / ((float) win_len - 1)));
    }

    return hann;
}

void pulse::gen_bbox(const int &frame_width, const int &frame_height, std::vector <cv::Rect> &bbox) {
    std::vector<int> x_range = std::vector < int > {0, frame_width};
    std::vector<int> y_range = std::vector < int > {0, frame_height};

    for (int i = 0; i < param.bbox_size.size(); i++) {
        for (int x = x_range.at(0);
             x <= x_range.at(1) - param.bbox_size.at(i); x = x +
                                                             floor(param.bbox_size.at(i) * param.bbox_step.at(i))) {
            for (int y = y_range.at(0);
                 y <= y_range.at(1) - param.bbox_size.at(i); y = y +
                                                                 floor(param.bbox_size.at(i) *
                                                                       param.bbox_step.at(i))) {
                bbox.push_back(cv::Rect(x, y, param.bbox_size.at(i), param.bbox_size.at(i)));
            }
        }
    }
}

cv::Mat pulse::gen_color_triplet(const cv::Mat &rgb, const std::vector <cv::Rect> &bbox) {
    if (rgb.empty()) {
        return cv::Mat::zeros(bbox.size(), 1, CV_32FC3);//？这里接收一个空图什么情况会发生？
    } else {
        cv::Mat rgb_f;
        rgb.convertTo(rgb_f, CV_32FC3);

        cv::Mat rgb_int;
        cv::integral(rgb_f, rgb_int, CV_32FC3);

        cv::Mat rgb_triplet = cv::Mat::zeros(bbox.size(), 1, CV_32FC3);

        for (int i = 0; i < bbox.size(); i++) {
            int x1 = bbox.at(i).x;
            int x2 = bbox.at(i).x + bbox.at(i).width - 1;
            int y1 = bbox.at(i).y;
            int y2 = bbox.at(i).y + bbox.at(i).height - 1;

            rgb_triplet.at<cv::Vec3f>(i, 0) = get_bbox_sum(rgb_int, x1, y1, x2, y2);
        }

        return rgb_triplet;
    }
}

cv::Vec3f pulse::get_bbox_sum(const cv::Mat &mat, int &x1, int &y1, int &x2, int &y2) {
    // Ensure the indices are within bounds
    x1 = std::max(x1, 0);
    y1 = std::max(y1, 0);
    x2 = std::min(x2, mat.cols - 1);
    y2 = std::min(y2, mat.rows - 1);

    cv::Vec3f vec_4 = mat.at<cv::Vec3f>(y2 + 1, x2 + 1);
    cv::Vec3f vec_3 = mat.at<cv::Vec3f>(y2 + 1, x1);
    cv::Vec3f vec_2 = mat.at<cv::Vec3f>(y1, x2 + 1);
    cv::Vec3f vec_1 = mat.at<cv::Vec3f>(y1, x1);
    cv::Vec3f vec = vec_4 + vec_1 - vec_2 - vec_3;

    return vec;
}


void normalize_dc(cv::Mat &trace) {
    cv::Mat trace_avg, trace_avg_mat;
    cv::reduce(trace, trace_avg, 1, cv::REDUCE_AVG);
    cv::repeat(trace_avg, 1, trace.cols, trace_avg_mat);
    cv::divide(trace, trace_avg_mat, trace);
}


cv::Mat pulse::extract_ppg(const cv::Mat &rgb_trace, const bool &night_flag) {
    // Extract and preprocess color channels
    cv::Mat color_channels[3] = {
            cv::Mat(rgb_trace.size(), CV_32FC1),
            cv::Mat(rgb_trace.size(), CV_32FC1),
            cv::Mat(rgb_trace.size(), CV_32FC1)
    };

    static const double bias = 1e-8; // this parameter can be tuned

    cv::Mat rgb_trace_clone = rgb_trace.clone();
    normalize_dc(rgb_trace_clone); // Normalize DC component
    cv::split(rgb_trace_clone, color_channels); // Split into color channels

    for (int i = 0; i < 3; i++) {
//        bandpass(color_channels[i], param.bandpassfilt); // Apply bandpass filter
        bandpass(color_channels[i], param.adaptive_bandpassfilt); // Apply bandpass filter
    }

    cv::Mat ppg_trace;
    if (night_flag) {
        // MEAN method
        ppg_trace = (color_channels[0] + color_channels[1] + color_channels[2]) / 3;
    } else {
        // Initialize matrices for processing
        cv::Mat trace = cv::Mat::zeros(3, rgb_trace.cols, CV_32FC1);

        // Process each row
        for (int i = 0; i < rgb_trace.rows; i++) {
            color_channels[0].row(i).copyTo(trace.row(0));
            color_channels[1].row(i).copyTo(trace.row(1));
            color_channels[2].row(i).copyTo(trace.row(2));

            cv::Mat ppg;

            // PBV method
            static cv::Mat A, B, C;
            mxu::Mat mxu_In_Mat_trace(trace);
            mxu::_InputArray mxu_In_Arr_trace(mxu_In_Mat_trace);
            mxu::Mat mxu_Out_Mat_A(A);
            mxu::_OutputArray mxu_Out_Arr_A(mxu_Out_Mat_A);
            mxu::gemm(mxu_In_Arr_trace, mxu_In_Arr_trace, 1, mxu::Mat(), 0, mxu_Out_Arr_A, mxu::GEMM_2_T);
            mxu_Out_Mat_A = mxu_Out_Arr_A.getMat();
            A = mxu_Out_Mat_A.toCvMat();

            //cv::gemm(trace, trace, 1, cv::Mat(), 0, A, cv::GEMM_2_T);
            B = cv::Mat::eye(cv::Size(3, 3), CV_32FC1);
            cv::scaleAdd(B, bias, A, C);
            cv::Mat c_Inv = C.inv(cv::DecompTypes::DECOMP_SVD);
            cv::Mat pbv_col = param.pbv.colRange(0, 3);

            mxu::Mat mxu_In_Mat_c_Inv(c_Inv);
            mxu::_InputArray mxu_In_Arr_c_Inv(mxu_In_Mat_c_Inv);
            mxu::Mat mxu_In_Mat_pbv_col(pbv_col);
            mxu::_InputArray mxu_In_Arr_pbv_col(mxu_In_Mat_pbv_col);

            mxu::Mat mxu_Out_Mat_C(C);
            mxu::_OutputArray mxu_Out_Arr_C(mxu_Out_Mat_C);
            mxu::gemm(mxu_In_Arr_pbv_col, mxu_In_Arr_c_Inv, 1, mxu::Mat(), 0, mxu_Out_Arr_C);
            mxu_Out_Mat_C = mxu_Out_Arr_C.getMat();
            C = mxu_Out_Mat_C.toCvMat();
            //cv::gemm(pbv_col, c_Inv, 1, cv::Mat(), 0, C);

            mxu::Mat mxu_In_Mat_C(C);
            mxu::_InputArray mxu_In_Arr_C(mxu_In_Mat_C);
            mxu::Mat mxu_Out_Mat_ppg(ppg);
            mxu::_OutputArray mxu_Out_Arr_ppg(mxu_Out_Mat_ppg);
            mxu::gemm(mxu_In_Arr_C, mxu_In_Arr_trace, 1, mxu::Mat(), 0, mxu_Out_Arr_ppg);
            mxu_Out_Mat_ppg = mxu_Out_Arr_ppg.getMat();
            ppg = mxu_Out_Mat_ppg.toCvMat();
            //cv::gemm(C, trace, 1, cv::Mat(), 0, ppg);

            // Normalize PPG signal
//        cv::Scalar avg, stddev;
//        cv::meanStdDev(ppg, avg, stddev);
//        ppg = (ppg - avg[0]) / (1e-3 + stddev[0]);
//        std::cout << "ppg.cols:  " << ppg.cols << " ppg.rows:  " << ppg.rows <<  " ppg.type:  " << ppg.type() << std::endl;
//        ppg.row(i) = ppg;
            ppg_trace.push_back(ppg);
        }
    }

    return ppg_trace;
}

cv::Mat pulse::extract_ppg(const cv::Mat &rgb_trace, cv::Mat &mean_trace, const bool &night_flag) {
    // Extract and preprocess color channels
    cv::Mat color_channels[3] = {
            cv::Mat(rgb_trace.size(), CV_32FC1),
            cv::Mat(rgb_trace.size(), CV_32FC1),
            cv::Mat(rgb_trace.size(), CV_32FC1)
    };

    static const double bias = 1e-8; // this parameter can be tuned

    cv::Mat rgb_trace_clone = rgb_trace.clone();
    normalize_dc(rgb_trace_clone); // Normalize DC component
    cv::split(rgb_trace_clone, color_channels); // Split into color channels
    cv::Mat mean_ppg_trace = (color_channels[0] + color_channels[1] + color_channels[2]) / 3;

    for (int i = 0; i < 3; i++) {
//        bandpass(color_channels[i], param.bandpassfilt); // Apply bandpass filter
        bandpass(color_channels[i], param.adaptive_bandpassfilt); // Apply bandpass filter
    }

    cv::Mat ppg_trace;
    if (night_flag) {
        // MEAN method
        ppg_trace = (color_channels[0] + color_channels[1] + color_channels[2]) / 3;
    } else {
        // Initialize matrices for processing
        cv::Mat trace = cv::Mat::zeros(3, rgb_trace.cols, CV_32FC1);

        // Process each row
        for (int i = 0; i < rgb_trace.rows; i++) {
            color_channels[0].row(i).copyTo(trace.row(0));
            color_channels[1].row(i).copyTo(trace.row(1));
            color_channels[2].row(i).copyTo(trace.row(2));

            cv::Mat ppg;

            // PBV method
            static cv::Mat A, B, C;
            mxu::Mat mxu_In_Mat_trace(trace);
            mxu::_InputArray mxu_In_Arr_trace(mxu_In_Mat_trace);
            mxu::Mat mxu_Out_Mat_A(A);
            mxu::_OutputArray mxu_Out_Arr_A(mxu_Out_Mat_A);
            mxu::gemm(mxu_In_Arr_trace, mxu_In_Arr_trace, 1, mxu::Mat(), 0, mxu_Out_Arr_A, mxu::GEMM_2_T);
            mxu_Out_Mat_A = mxu_Out_Arr_A.getMat();
            A = mxu_Out_Mat_A.toCvMat();

            //cv::gemm(trace, trace, 1, cv::Mat(), 0, A, cv::GEMM_2_T);
            B = cv::Mat::eye(cv::Size(3, 3), CV_32FC1);
            cv::scaleAdd(B, bias, A, C);
            cv::Mat c_Inv = C.inv(cv::DecompTypes::DECOMP_SVD);
            cv::Mat pbv_col = param.pbv.colRange(0, 3);

            mxu::Mat mxu_In_Mat_c_Inv(c_Inv);
            mxu::_InputArray mxu_In_Arr_c_Inv(mxu_In_Mat_c_Inv);
            mxu::Mat mxu_In_Mat_pbv_col(pbv_col);
            mxu::_InputArray mxu_In_Arr_pbv_col(mxu_In_Mat_pbv_col);

            mxu::Mat mxu_Out_Mat_C(C);
            mxu::_OutputArray mxu_Out_Arr_C(mxu_Out_Mat_C);
            mxu::gemm(mxu_In_Arr_pbv_col, mxu_In_Arr_c_Inv, 1, mxu::Mat(), 0, mxu_Out_Arr_C);
            mxu_Out_Mat_C = mxu_Out_Arr_C.getMat();
            C = mxu_Out_Mat_C.toCvMat();
            //cv::gemm(pbv_col, c_Inv, 1, cv::Mat(), 0, C);

            mxu::Mat mxu_In_Mat_C(C);
            mxu::_InputArray mxu_In_Arr_C(mxu_In_Mat_C);
            mxu::Mat mxu_Out_Mat_ppg(ppg);
            mxu::_OutputArray mxu_Out_Arr_ppg(mxu_Out_Mat_ppg);
            mxu::gemm(mxu_In_Arr_C, mxu_In_Arr_trace, 1, mxu::Mat(), 0, mxu_Out_Arr_ppg);
            mxu_Out_Mat_ppg = mxu_Out_Arr_ppg.getMat();
            ppg = mxu_Out_Mat_ppg.toCvMat();
            //cv::gemm(C, trace, 1, cv::Mat(), 0, ppg);

            // Normalize PPG signal
//        cv::Scalar avg, stddev;
//        cv::meanStdDev(ppg, avg, stddev);
//        ppg = (ppg - avg[0]) / (1e-3 + stddev[0]);
//        std::cout << "ppg.cols:  " << ppg.cols << " ppg.rows:  " << ppg.rows <<  " ppg.type:  " << ppg.type() << std::endl;
//        ppg.row(i) = ppg;
            ppg_trace.push_back(ppg);
        }
    }

    return ppg_trace;
}

// 矩阵操作，避免for循环
//cv::Mat pulse::extract_ppg(cv::Mat &rgb_trace, const bool &night_flag) {
//// Extract and preprocess color channels
//    cv::Mat color_channels[3];
//    cv::split(rgb_trace, color_channels);
//
//    static const double bias = 1e-8; // this parameter can be tuned
//
//    // Normalize and bandpass all channels at once
//    for (int i = 0; i < 3; i++) {
//        normalize_dc(color_channels[i]); // Normalize DC component
//        bandpass(color_channels[i], param.bandpassfilt); // Apply bandpass filter
//    }
//
//    // Stack channels vertically (3 x N matrix)
//    cv::Mat trace;
//    cv::vconcat(color_channels[0].reshape(1, 1),
//                color_channels[1].reshape(1, 1), trace);
//    cv::vconcat(trace, color_channels[2].reshape(1, 1), trace);
//
//    cv::Mat ppg_trace;
//    if (night_flag) {
//        // MEAN method - compute mean across all channels
//        cv::reduce(trace, ppg_trace, 0, cv::REDUCE_AVG);
//        ppg_trace = ppg_trace.reshape(1, rgb_trace.rows);
//    } else {
//        // PBV method
//        static cv::Mat A, B, C;
//        mxu::Mat mxu_In_Mat_trace(trace);
//        mxu::_InputArray mxu_In_Arr_trace(mxu_In_Mat_trace);
//        mxu::Mat mxu_Out_Mat_A(A);
//        mxu::_OutputArray mxu_Out_Arr_A(mxu_Out_Mat_A);
//        mxu::gemm(mxu_In_Arr_trace, mxu_In_Arr_trace, 1, mxu::Mat(), 0, mxu_Out_Arr_A, mxu::GEMM_2_T);
//        mxu_Out_Mat_A = mxu_Out_Arr_A.getMat();
//        A = mxu_Out_Mat_A.toCvMat();
//
//        //cv::gemm(trace, trace, 1, cv::Mat(), 0, A, cv::GEMM_2_T);
//        B = cv::Mat::eye(cv::Size(3, 3), CV_32FC1);
//        cv::scaleAdd(B, bias, A, C);
//        cv::Mat c_Inv = C.inv(cv::DecompTypes::DECOMP_SVD);
//        cv::Mat pbv_col = param.pbv.colRange(0, 3);
//
//        mxu::Mat mxu_In_Mat_c_Inv(c_Inv);
//        mxu::_InputArray mxu_In_Arr_c_Inv(mxu_In_Mat_c_Inv);
//        mxu::Mat mxu_In_Mat_pbv_col(pbv_col);
//        mxu::_InputArray mxu_In_Arr_pbv_col(mxu_In_Mat_pbv_col);
//
//        mxu::Mat mxu_Out_Mat_C(C);
//        mxu::_OutputArray mxu_Out_Arr_C(mxu_Out_Mat_C);
//        mxu::gemm(mxu_In_Arr_pbv_col, mxu_In_Arr_c_Inv, 1, mxu::Mat(), 0, mxu_Out_Arr_C);
//        mxu_Out_Mat_C = mxu_Out_Arr_C.getMat();
//        C = mxu_Out_Mat_C.toCvMat();
//        //cv::gemm(pbv_col, c_Inv, 1, cv::Mat(), 0, C);
//
//        mxu::Mat mxu_In_Mat_C(C);
//        mxu::_InputArray mxu_In_Arr_C(mxu_In_Mat_C);
//        mxu::Mat mxu_Out_Mat_ppg(ppg_trace);
//        mxu::_OutputArray mxu_Out_Arr_ppg(mxu_Out_Mat_ppg);
//        mxu::gemm(mxu_In_Arr_C, mxu_In_Arr_trace, 1, mxu::Mat(), 0, mxu_Out_Arr_ppg);
//        mxu_Out_Mat_ppg = mxu_Out_Arr_ppg.getMat();
//        ppg_trace = mxu_Out_Mat_ppg.toCvMat();
//        //cv::gemm(C, trace, 1, cv::Mat(), 0, ppg);
//        ppg_trace = ppg_trace.reshape(1, rgb_trace.rows);
//    }
//    // Normalize PPG signal
//    cv::Mat mean, stddev;
//
//    // 按行计算均值
//    cv::reduce(ppg_trace, mean, 1, cv::REDUCE_AVG);
//
//    // 按行计算标准差
//    cv::Mat squared, mean_squared;
//    cv::pow(ppg_trace, 2, squared);
//    cv::reduce(squared, mean_squared, 1, cv::REDUCE_AVG);
//    cv::sqrt(mean_squared - mean.mul(mean), stddev);
//
//    // 扩展均值和标准差，使其可以进行逐元素运算
//    cv::Mat mean_expanded, stddev_expanded;
//    cv::repeat(mean, 1, ppg_trace.cols, mean_expanded);
//    cv::repeat(stddev, 1, ppg_trace.cols, stddev_expanded);
//
//    // 归一化
//    ppg_trace = (ppg_trace - mean_expanded) / (1e-3 + stddev_expanded);
//
//    return ppg_trace;
//}

void pulse::overlap_add(const cv::Mat &val, cv::Mat &buf, int &len) {
    if (val.empty()) return;

    if (buf.empty()) {
        val.copyTo(buf);
    } else {
        temp_buf.create(buf.rows, buf.cols + 1, buf.type());
        cv::hconcat(buf, cv::Mat::zeros(1, 1, CV_32FC1), temp_buf);
        buf = temp_buf;

        if (buf.cols > len) {
            buf.colRange(1, buf.cols).copyTo(buf);
        }
        cv::add(buf.colRange(buf.cols - val.cols, buf.cols), val, buf.colRange(buf.cols - val.cols, buf.cols));
        // 最后一个值*2
        cv::multiply(buf.colRange(buf.cols - 1, buf.cols), 2, buf.colRange(buf.cols - 1, buf.cols));
    }
}

void pulse::overlap_add(const std::vector<float> &val, std::vector<float> &buf, int &len) {
    if (val.empty()) return;

    if (buf.empty()) {
        buf = val;
    } else {
        buf.push_back(0);

        for (int i = 0; i < val.size(); i++) {
            buf.at(buf.size() - val.size() + i) += val.at(i);
        }

        if (buf.size() > len) {
            buf.erase(buf.begin());
        }
    }
}

void pulse::calc_heartrate(const cv::Mat &pulse, int &heartrate, const float activity) {
    if (pulse.empty()) {
        heartrate = 0;
        return;
    }

    // zero mean
    cv::Mat pulse_n;
    cv::subtract(pulse, cv::mean(pulse), pulse_n);

    // zero padding
    cv::Mat pulse_zp;
    cv::hconcat(pulse_n, cv::Mat::zeros(pulse_n.rows, param.fps * 60 - pulse_n.cols, CV_32FC1), pulse_zp);

    // spectrum
    cv::Mat spec = gen_spectrum(pulse_zp);

    // pulse rate
    int rate = -1;
    double maxval = 0;
    cv::minMaxIdx(spec.t(), 0, &maxval, 0, &rate);
    heartrate = rate;
    int max_count = 0;
    int max_bin_index = -1;
    int avg_in_max_bin = 0;
    int bins_above_10_count = 0;
    std::vector<float> values_in_max_bin;
    std::unordered_map<int, int> peak_counts;
    float stdev = 0;
    if (heartrate >= param.min_heartrate && heartrate <= param.max_heartrate) {
        int bins = 80;
        cv::Mat hist;
        int histSize[] = {bins};
        float hrRange[] = {float(param.min_heartrate), float(param.max_heartrate)};
        const float *ranges[] = {hrRange};
        cv::calcHist(&heartrate_trace, 1, 0, cv::Mat(), hist, 1, histSize, ranges);

        double max_val = 0;
        cv::minMaxLoc(hist, 0, &max_val);

        int maxBinIndex = 0;
        for (int i = 1; i < bins; i++) {
            if (hist.at<float>(i) > hist.at<float>(maxBinIndex)) {
                maxBinIndex = i;
            }
        }

        int maxBinRangeStart = cvRound(hrRange[0] + maxBinIndex * (hrRange[1] - hrRange[0]) / bins);
        int maxBinRangeEnd = cvRound(hrRange[0] + (maxBinIndex + 1) * (hrRange[1] - hrRange[0]) / bins);
        std::vector<float> values_in_max_bin;

        for (int i = 0; i < heartrate_trace.cols; ++i) {
            float value = heartrate_trace.at<float>(0, i);
            if (value >= maxBinRangeStart && value <= maxBinRangeEnd) {
                values_in_max_bin.push_back(value);
            }
        }

        if (!values_in_max_bin.empty()) {
            avg_in_max_bin = std::accumulate(values_in_max_bin.begin(), values_in_max_bin.end(), 0.0f) /
                             values_in_max_bin.size();
        }

        if (activity < param.activity_thr)
            update_rate_trace(cv::Mat(1, 1, CV_32FC1, (float) heartrate), heartrate_trace,
                              param.heartrate_buffer_len);
        else
            setAdaptiveBandpass(0, 0);

        for (int i = 0; i < bins; i++) {

            int bin_value = cvRound(hrRange[0] + i * (hrRange[1] - hrRange[0]) / bins);
            int bin_count = cvRound(hist.at<float>(i));

            if (bin_count > 10) {  // 当前簇的计数
                peak_counts[bin_value] += bin_count;
                bins_above_10_count++;
            }
        }
        stdev = calculateWeightedStd(peak_counts);
    }

    if (heartrate_trace.cols < param.heartrate_thresh_len || stdev > param.std_thresh) {
        heartrate = 0;
    } else {  // max_hr - min_hr < 10
        heartrate = avg_in_max_bin;
    }

}

// 设置自适应滤波范围
void pulse::setAdaptiveBandpass(int heartrate) {
    if (heartrate >= 60 && heartrate <= 100) {
        param.adaptive_bandpassfilt[0] = 3;
        param.adaptive_bandpassfilt[1] = 6;  // level 1
//        std::cout<<"level 1 "<<std::endl;
    } else if (heartrate > 100 && heartrate <= 140) {
        param.adaptive_bandpassfilt[0] = 4;
        param.adaptive_bandpassfilt[1] = 8;  // level 2
//        std::cout<<"level 2 "<<std::endl;l
    } else if (heartrate > 140 && heartrate <= 180) {
        param.adaptive_bandpassfilt[0] = 5;
        param.adaptive_bandpassfilt[1] = 9;  // level 3
//        std::cout<<"level 3 "<<std::endl;
    } else {
        param.adaptive_bandpassfilt[0] = 3;
        param.adaptive_bandpassfilt[1] = 9;  // default
//        std::cout<<"default "<<std::endl;
    }
}

void pulse::setAdaptiveBandpass(int heartrate, int smooth_ratio) {
    if (smoothed_ratio > 0.12) {
        if (heartrate >= 60 && heartrate <= 100) {
            param.adaptive_bandpassfilt[0] = 3;
            param.adaptive_bandpassfilt[1] = 6;  // level 1
//        std::cout<<"level 1 "<<std::endl;
        } else if (heartrate > 100 && heartrate <= 140) {
            param.adaptive_bandpassfilt[0] = 4;
            param.adaptive_bandpassfilt[1] = 8;  // level 2
//        std::cout<<"level 2 "<<std::endl;l
        } else if (heartrate > 140 && heartrate <= 180) {
            param.adaptive_bandpassfilt[0] = 5;
            param.adaptive_bandpassfilt[1] = 9;  // level 3
//        std::cout<<"level 3 "<<std::endl;
        }
        else {
            param.adaptive_bandpassfilt[0] = 3;
            param.adaptive_bandpassfilt[1] = 9;  // default
        }
    } else {
        param.adaptive_bandpassfilt[0] = 3;
        param.adaptive_bandpassfilt[1] = 9;  // default
//        std::cout<<"default "<<std::endl;
    }
}

void pulse::update_rate_trace(const cv::Mat &val, cv::Mat &trace, int &len) {
    if (val.empty()) return;

    if (trace.empty()) {
        val.copyTo(trace);
    } else {
        if (trace.cols < len) {
            cv::hconcat(trace, val.col(val.cols - 1), trace);
        } else {
            cv::hconcat(trace.colRange(1, trace.cols), val.col(val.cols - 1), trace);
        }
    }
}

cv::Mat pulse::gen_spectrum(const cv::Mat &trace) {
    cv::Mat fft;
    cv::Mat tmp[2] = {trace, cv::Mat::zeros(trace.size(), trace.type())};
    cv::merge(tmp, 2, fft);

    mxu::Mat mxu_fft(fft);
    mxu::_InputArray in_fft(mxu_fft);
    mxu::Mat output_fft;  // 创建输出矩阵
    mxu::_OutputArray out_fft(output_fft);
    mxu::dft(in_fft, out_fft, mxu::DFT_SCALE + mxu::DFT_COMPLEX_OUTPUT + mxu::DFT_ROWS);
    mxu::Mat o_fft = out_fft.getMat();
    fft = o_fft.toCvMat();
    //cv::dft(fft, fft, cv::DFT_SCALE + cv::DFT_COMPLEX_OUTPUT + cv::DFT_ROWS);
    cv::Mat fft_mag;
    cv::split(fft.colRange(0, floor(fft.cols / 2) - 1), tmp);
    cv::magnitude(tmp[0], tmp[1], fft_mag);

    // 去除adaptive_bandpassfilt外的值
    cv::Mat fft_band = cv::Mat::zeros(fft.size(), CV_32FC1);
    fft_mag.colRange(param.adaptive_bandpassfilt[0] * 20 - 20, param.adaptive_bandpassfilt[1] * 20).copyTo(
            fft_band.colRange(param.adaptive_bandpassfilt[0] * 20 - 20, param.adaptive_bandpassfilt[1] * 20));  // 确保出值范围最少40 bpm

    return fft_band;
}

void pulse::bandpass(cv::Mat &trace, const float (&band)[2]) {
    cv::Mat fft;
    cv::Mat tmp[2] = {trace, cv::Mat::zeros(trace.size(), trace.type())};
    cv::merge(tmp, 2, fft);

    mxu::Mat mxu_fft(fft);
    mxu::_InputArray in_fft(mxu_fft);
    mxu::Mat output_fft;  // 创建输出矩阵
    mxu::_OutputArray out_fft(output_fft);
    mxu::dft(in_fft, out_fft, mxu::DFT_COMPLEX_OUTPUT + mxu::DFT_ROWS);
    mxu::Mat o_fft = out_fft.getMat();
    fft = o_fft.toCvMat();

    cv::Mat fft_band = cv::Mat::zeros(fft.size(), CV_32FC2);
    fft.colRange(band[0], band[1]).copyTo(fft_band.colRange(band[0], band[1]));

    mxu::Mat mxu_band(fft_band);
    mxu::_InputArray in_mxu_band(mxu_band);
    mxu::Mat output_trace;
    mxu::_OutputArray out_trace(output_trace);
    mxu::dft(in_mxu_band, out_trace, mxu::DFT_SCALE + mxu::DFT_REAL_OUTPUT + mxu::DFT_ROWS + mxu::DFT_INVERSE);
    output_trace = out_trace.getMat();
    trace = output_trace.toCvMat();
}


void pulse::reset() {
    heartrate_trace.release();
    temp_buf.release();
    PPG_bgr.release();
    param.adaptive_bandpassfilt[0] = 3;
    param.adaptive_bandpassfilt[1] = 9;
}


