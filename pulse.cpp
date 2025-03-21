#include "pulse.h"

pulse::pulse(const cv::Size frame_size, const int fps) {
    param.fps = fps;
    param.frame_size = frame_size;
    param.win_len = fps * 3; // 3 sec//4sec
    param.rate_len = fps * 10; // 10 sec;
    param.live_len = fps * 5;
    param.heartrate_buffer_len = fps * 20;
    gen_bbox(frame_size.width, frame_size.height, bbox);
//    hann = create_hann(param.rate_len);
}

pulse_info pulse::detect(const cv::Mat rgb, const cv::Rect faceroi, const bool night_flag,const float face_id) {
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
            cv::Mat trace = extract_ppg(rgb_trace, night_flag);
            cv::Mat ppg_trace_bgr = trace;

            cv::Mat snr_bgr = gen_snr(ppg_trace_bgr);
            cv::Mat sort_idx_bgr;
            cv::sortIdx(snr_bgr, sort_idx_bgr, cv::SORT_DESCENDING + cv::SORT_EVERY_COLUMN);

            bbox_topK_bgr.clear();
            /********************Liveness Detection********************************/
            std::vector<int> valid_indices; // 用于存储满足条件的索引
            for (int i = 0; i < snr_bgr.rows; ++i) {
                // 判断每行的第一个元素是否大于信噪比阈值
                if (snr_bgr.at<float>(i, 0) > param.snr_threshold) {
                    valid_indices.push_back(i); // 如果满足条件，保存当前索引
                }
            }

            int num_valid_boxes = valid_indices.size(); // 获取满足条件的索引个数
            // 计算有效框的比例（有效框数 / 总框数）
            float ratio = static_cast<float>(num_valid_boxes) / bbox.size();

            ratio_trace.push_back(ratio); // 将当前的有效比例添加到跟踪列表
            // 如果跟踪列表长度超过设定值，则移除最早的一个比例
            if (ratio_trace.size() > param.live_len) {
                ratio_trace.erase(ratio_trace.begin());
            }

            // 计算跟踪列表中的比例的平均值作为平滑后的比例
            smoothed_ratio = std::accumulate(ratio_trace.begin(), ratio_trace.end(), 0.0f) / ratio_trace.size();

            /**************************************************************************/
            if (num_valid_boxes < sort_idx_bgr.rows) {
                cv::Mat ppg_sel_bgr;
                //int min_box = std::min(param.select_topK, num_valid_boxes);
                if (num_valid_boxes < 10) {
                    for (int i = 0; i < param.select_topK; i++) {
                        ppg_sel_bgr.push_back(ppg_trace_bgr.row(sort_idx_bgr.at<int>(i, 0)));
                        bbox_topK_bgr.push_back(bbox.at(sort_idx_bgr.at<int>(i, 0))); // 将对应的边界框添加到 box_sel

                    }
                } else {
                    for (int i = 0; i < num_valid_boxes; ++i) {
                        ppg_sel_bgr.push_back(ppg_trace_bgr.row(valid_indices[i]));

                        bbox_topK_bgr.push_back(bbox.at(valid_indices[i]));
                    }
                }
                cv::reduce(ppg_sel_bgr, ppg_bgr, 0, cv::REDUCE_AVG);
            } else {
                cv::reduce(ppg_trace_bgr, ppg_bgr, 0, cv::REDUCE_AVG);
            }
            // normalize
            cv::Scalar avg, stddev;
            cv::meanStdDev(ppg_bgr, avg, stddev);
            ppg_bgr = (ppg_bgr - avg[0]) / (stddev[0]);
        } else {
            ppg_bgr = cv::Mat::zeros(1, rgb_trace.cols, CV_32FC1);
        }

        // overlap add
        overlap_add(ppg_bgr, PPG_bgr, param.rate_len);

        // calculate HR and Q
        calc_heartrate(PPG_bgr, pi.heartrate, face_id,pi.ppg_qual);
        pi.ppg_signal = (std::vector < float > )(PPG_bgr.reshape(1, 1));
    }

    return pi;
}

void pulse::concatenate(const cv::Mat val, cv::Mat &trace, int len) {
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

cv::Mat pulse::gen_snr(const cv::Mat trace) {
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

    cv::Mat snr;
    cv::divide(spec_max, spec_res + 1e-3, snr);

    return snr;
}

cv::Mat pulse::create_hann(int win_len) {
    cv::Mat hann = cv::Mat(1, win_len, CV_32FC1);

    for (int i = 0; i < win_len; i++) {
        hann.at<float>(0, i) = 0.5 * (1 - cos((float) 2 * 3.14159265358979323846f * i / ((float) win_len - 1)));
    }

    return hann;
}

void pulse::gen_bbox(const int frame_width, const int frame_height, std::vector <cv::Rect> &bbox) {
    std::vector<int> x_range = std::vector < int > {0, frame_width};
    std::vector<int> y_range = std::vector < int > {0, frame_height};

    for (int i = 0; i < param.bbox_size.size(); i++) {
        for (int x = x_range.at(0);
             x <= x_range.at(1) - param.bbox_size.at(i); x = x + floor(param.bbox_size.at(i) * param.bbox_step.at(i))) {
            for (int y = y_range.at(0); y <= y_range.at(1) - param.bbox_size.at(i); y = y +
                                                                                        floor(param.bbox_size.at(i) *
                                                                                              param.bbox_step.at(i))) {
                bbox.push_back(cv::Rect(x, y, param.bbox_size.at(i), param.bbox_size.at(i)));
            }
        }
    }
}

cv::Mat pulse::gen_color_triplet(const cv::Mat rgb, const std::vector <cv::Rect> bbox) {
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

cv::Vec3f pulse::get_bbox_sum(const cv::Mat mat, int x1, int y1, int x2, int y2) {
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


void normalize_dc(cv::Mat trace) {
    cv::Mat trace_avg, trace_avg_mat;
    cv::reduce(trace, trace_avg, 1, cv::REDUCE_AVG);
    cv::repeat(trace_avg, 1, trace.cols, trace_avg_mat);
    cv::divide(trace, trace_avg_mat, trace);
}

cv::Mat pulse::extract_ppg(cv::Mat &rgb_trace, const bool night_flag) {
    // Extract and preprocess color channels
    std::vector <cv::Mat> color_channels(3);

    for (int i = 0; i < 3; i++) {
        cv::extractChannel(rgb_trace, color_channels[i], i);
        normalize_dc(color_channels[i]); // Normalize DC component
        bandpass(color_channels[i], param.bandpassfilt); // Apply bandpass filter
    }

    // Initialize matrices for processing
    cv::Mat trace = cv::Mat::zeros(3, rgb_trace.cols, CV_32FC1);
    cv::Mat ppg_trace;

    // Process each row
    for (int i = 0; i < rgb_trace.rows; i++) {
        color_channels[0].row(i).copyTo(trace.row(0));
        color_channels[1].row(i).copyTo(trace.row(1));
        color_channels[2].row(i).copyTo(trace.row(2));
        cv::Mat ppg;

        if (night_flag) {
            // MEAN method
            cv::reduce(trace, ppg, 0, cv::REDUCE_AVG);
        } else {
            // PBV method
            double bias = 1e-8; // this parameter can be tuned
            cv::Mat A, B, C;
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
        }
        // Normalize PPG signal
        cv::Scalar avg, stddev;
        cv::meanStdDev(ppg, avg, stddev);
        ppg = (ppg - avg[0]) / (1e-3 + stddev[0]);

        ppg_trace.push_back(ppg);
    }

    return ppg_trace;
}

void pulse::overlap_add(const cv::Mat val, cv::Mat &buf, int len) {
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
    }
}

void pulse::overlap_add(const std::vector<float> val, std::vector<float> &buf, int len) {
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


void customCalcHistv2(const std::vector<int>& data, const std::vector<float>& quality_data, std::vector<int>& hist, std::vector<float>& quality_sum, int bins, int min_range, int max_range) {
    // Calculate the width of each bin
    float bin_width = static_cast<float>(max_range - min_range) / bins;

    // Initialize the histogram and quality sum accumulator
    hist.resize(bins, 0);
    quality_sum.resize(bins, 0.0f);

    // Iterate through data and categorize into corresponding bins
    for (int i = 0; i < data.size(); ++i) {
        int value = data[i];
        float quality = quality_data[i]; // Get the quality for this heart rate

        // If the value is within the valid range
        if (value >= min_range && value <= max_range) {
            // Calculate which bin it belongs to
            int bin_index = static_cast<int>((value - min_range) / bin_width);
            // Prevent exceeding the upper bound of the bins
            if (bin_index == bins) {
                bin_index--;
            }
            // Increment the corresponding bin's count
            hist[bin_index]++;
            // Add the quality to the corresponding bin
            quality_sum[bin_index] += quality;
        }
    }
}

void pulse::calc_heartrate(const cv::Mat pulse, int &heartrate, float face_id, float& quality) {
    if (pulse.empty()) {
        heartrate = 0;
        return;
    }
    float max_count = 0;
    if (face_id != previous_face_id) {
// 如果不同，清空 heartrate_trace
        heartrate_trace.release();  // 或者你可以使用 heartrate_trace = cv::Mat(); 来清空
        max_count = 0;
        std::cout << "Face ID changed, clearing heartrate trace." << std::endl;
    }
    previous_face_id = face_id;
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

    // pulse quality
    quality = (float)maxval / (cv::sum(spec).val[0] - maxval);


    int max_bin_index = -1;
    int max_bin_lower = 0;
    int max_bin_upper = 0;
    int avg_in_max_bin = 0;
    double stdev = 0;
    if (heartrate >= param.min_heartrate && heartrate <= param.max_heartrate) {
        update_rate_trace(cv::Mat(1, 1, CV_32FC1, (float)heartrate), heartrate_trace, param.heartrate_buffer_len);
        update_rate_trace(cv::Mat(1, 1, CV_32FC1, (float)quality), quality_trace, param.heartrate_buffer_len);
        int bins = 80;
        std::vector<int> hist; // Store histogram counts
        std::vector<float> quality_sum; // Store cumulative quality values per bin
        float hrRange[] = {float(param.min_heartrate), float(param.max_heartrate)};
        const float* ranges[] = {hrRange};
        customCalcHistv2(heartrate_trace, quality_trace, hist, quality_sum, bins, param.min_heartrate, param.max_heartrate);

        int hist_w = 2400;
        int hist_h = 500;
        int bin_w = cvRound((double) hist_w / bins);
        cv::Mat histImage(hist_h, hist_w, CV_8UC1, cv::Scalar(0));

        double max_val = 0;
        auto max_it = std::max_element(hist.begin(), hist.end());
        max_val = *max_it;
        int maxBinIndex = std::distance(hist.begin(), max_it);


        std::vector<float> values_in_max_bin;

        for (int i = 1; i < bins; i++) {
            int bin_value = cvRound(param.min_heartrate + i * (param.max_heartrate - param.min_heartrate) / bins);
            int bin_count = hist[i];
            float bin_quality_sum = quality_sum[i];  // Get the total quality for this bin

            // Find the bin with maximum quality
            if (bin_quality_sum > max_count) {
                max_count = bin_quality_sum;
                max_bin_index = i;
            }

            max_bin_lower = param.min_heartrate + max_bin_index  * (param.max_heartrate - param.min_heartrate) / bins;
            max_bin_upper = param.min_heartrate + (max_bin_index + 1) * (param.max_heartrate - param.min_heartrate) / bins;

            for (int i = 0; i < heartrate_trace.cols; ++i) {
                float value = heartrate_trace.at<float>(0, i);
                if (value >= (float)max_bin_lower && value <= (float)max_bin_upper) {
                    values_in_max_bin.push_back(value);
                }
            }
            if (!values_in_max_bin.empty()) {
                avg_in_max_bin = std::accumulate(values_in_max_bin.begin(), values_in_max_bin.end(), 0.0f) / values_in_max_bin.size();

            }

        }

    }
    //std::cout<<"max_quality:"<<max_count<<std::endl;

    if (max_count < 2) {
        heartrate = 0;
    } else {
        heartrate = avg_in_max_bin;
    }
}
void pulse::update_rate_trace(const cv::Mat val, cv::Mat &trace, int len) {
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

cv::Mat pulse::gen_spectrum(const cv::Mat trace) {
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

    return fft_mag;
}

void pulse::bandpass(cv::Mat &trace, const float band[2]) {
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


