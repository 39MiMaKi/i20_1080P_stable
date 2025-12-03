#include "breath.h"

breath::breath(const cv::Size frame_size, const int fps) {
    param.fps = fps;
    param.frame_size = frame_size;

    gen_bbox(param.frame_size.width, param.frame_size.height, param.bbox);

    param.motion_len = 3 * fps; // 3 sec length
    param.localtrace_resp_len = 30 * fps; // 15 sec length
    param.localtrace_acti_len = 3 * fps; // 10 sec length

    param.detrend_mat = createC(param.motion_len, 0.1, 1000);
    param.hann = create_hann(param.localtrace_resp_len);

    param.globaltrace_resprate_len = fps * 5; // 5-sec buffer
    param.globaltrace_activity_len = fps * 1; // 3-sec buffer

    param.activity_thr_low = 0.1; // activity threshold low
    param.activity_thr_hig = 3; // activity threshold high
    param.qual_thr = 5; // 5;

    param.breath_signal_len = 1 * 60 * fps; // 1 min buffer
    param.activity_signal_len = 1 * 60 * fps; // 1 min buffer
    param.breathrate_len = 1 * 60 * fps; // 1 min buffer

//    param.topK = (int) (param.bbox.size() * 0.25);
    param.topK = 10;
    param.motion_flag = false;

}

breath_info breath::detect(const cv::Mat &rgb) {

    // update frame buffer
    update_frame_buffer(rgb, imbuf);

    // generate local shifts
    std::vector <cv::Mat> shifts = gen_xy_shifts(imbuf);

    // generate breath trace
    cv::Mat breath_trace = gen_breath_trace(shifts.at(0), shifts.at(1));

    // generate activity
    float activity = gen_activity_trace(shifts.at(2));



    // generate breath rate
    int breathrate = calc_breathrate2(breath_trace, activity);

    modify_breathshape(breath_trace);

    // set breath_info
    breath_info bi;
    concatenate(breath_trace, bi.breath_signal, param.breath_signal_len); // generate breath signal
    concatenate(activity, bi.activity_signal, param.activity_signal_len); // generat activity signal
    concatenate((float) breathrate, bi.breath_rates, param.breathrate_len); // generat activity signal

    bi.motion_flag = param.motion_flag;

    return bi;
}

void breath::update_frame_buffer(const cv::Mat &frame, std::deque <cv::Mat> &imbuf) {
    if (frame.empty()) return;

    cv::Mat gray, grayf;

    // check frame channel
    if (frame.channels() > 1) {
        cv::cvtColor(frame, gray, cv::COLOR_RGB2GRAY);
        gray.convertTo(grayf, CV_32FC1, INV_255); // convert uint8 to float32, 255 to 1
    } else {
        frame.convertTo(grayf, CV_32FC1, INV_255); // convert uint8 to float32, 255 to 1
    }

    imbuf.push_back(grayf);

    if (imbuf.size() == 6) // N-1 frames buffer (change from 4 to 6)
    {
        imbuf.pop_front();
    }
}

/*
std::vector <cv::Mat> breath::gen_xy_shifts(const std::deque <cv::Mat>& imbuf)
{
    if (imbuf.size() < 2)
    {
        static cv::Mat localdx = cv::Mat::zeros(param.bbox.size(), 1, CV_32FC1);
        static cv::Mat localdy = cv::Mat::zeros(param.bbox.size(), 1, CV_32FC1);
        static cv::Mat localdt = cv::Mat::zeros(param.bbox.size(), 1, CV_32FC1);

        return std::vector < cv::Mat > {localdx, localdy, localdt};
    }
    else
    {
        //cv::Mat frame_sub = imbuf.at(0) - imbuf.at(imbuf.size() - 1);
        //cv::Mat frame_add = (imbuf.at(0) + imbuf.at(imbuf.size() - 1)) / 2;
        cv::Mat frame_pre = imbuf.at(0).clone();
        cv::Mat frame_cur = imbuf.at(imbuf.size() - 1).clone();
        cv::Mat frame_sub = frame_pre - frame_cur;
        cv::Mat frame_add = (frame_pre + frame_cur) / 2;

        static cv::Mat dx, dy, dt;
        cv::filter2D(frame_pre, dx, CV_32FC1, param.kernel_dx, cv::Point(-1, -1), 0, cv::BORDER_REPLICATE);
        cv::filter2D(frame_pre, dy, CV_32FC1, param.kernel_dy, cv::Point(-1, -1), 0, cv::BORDER_REPLICATE);
        cv::divide(frame_sub, frame_add + 1e-3, dt);
        //        dt = frame_sub;

        static cv::Mat dydt, dxdt;
        static cv::Mat idydt, idxdt, idt;
        cv::multiply(dy, dt, dydt);
        cv::integral(dydt, idydt, CV_32FC1);
        cv::multiply(dx, dt, dxdt);
        cv::integral(dxdt, idxdt, CV_32FC1);
        cv::integral(dt, idt, CV_32FC1);

        static cv::Mat localdx = cv::Mat::zeros(param.bbox.size(), 1, CV_32FC1);
        static cv::Mat localdy = cv::Mat::zeros(param.bbox.size(), 1, CV_32FC1);
        static cv::Mat localdt = cv::Mat::zeros(param.bbox.size(), 1, CV_32FC1);

        for (int i = 0; i < param.bbox.size(); i++)
        {
            int x1 = param.bbox.at(i).x;
            int x2 = param.bbox.at(i).x + param.bbox.at(i).width - 1;
            int y1 = param.bbox.at(i).y;
            int y2 = param.bbox.at(i).y + param.bbox.at(i).height - 1;

            float sum_dydt = idydt.at<float>(y2 + 1, x2 + 1) + idydt.at<float>(y1, x1) - idydt.at<float>(y2 + 1, x1) - idydt.at<float>(y1, x2 + 1);
            float sum_dxdt = idxdt.at<float>(y2 + 1, x2 + 1) + idxdt.at<float>(y1, x1) - idxdt.at<float>(y2 + 1, x1) - idxdt.at<float>(y1, x2 + 1);
            float sum_dt = idt.at<float>(y2 + 1, x2 + 1) + idt.at<float>(y1, x1) - idt.at<float>(y2 + 1, x1) - idt.at<float>(y1, x2 + 1);

            float ux = sum_dydt;
            float uy = sum_dxdt;

            localdx.at<float>(i, 0) = ux / param.bbox.at(i).area();
            localdy.at<float>(i, 0) = uy / param.bbox.at(i).area();
            localdt.at<float>(i, 0) = 100 * sum_dt / param.bbox.at(i).area();
        }

        return std::vector < cv::Mat > {localdx, localdy, localdt};
    }
}
*/


std::vector <cv::Mat> breath::gen_xy_shifts(const std::deque <cv::Mat> &imbuf) {
    if (imbuf.size() < 2) {
        static cv::Mat localdx = cv::Mat::zeros(param.bbox.size(), 1, CV_32FC1);
        static cv::Mat localdy = cv::Mat::zeros(param.bbox.size(), 1, CV_32FC1);
        static cv::Mat localdt = cv::Mat::zeros(param.bbox.size(), 1, CV_32FC1);

        return std::vector < cv::Mat > {localdx, localdy, localdt};
    } else {
        //cv::Mat frame_sub = imbuf.at(0) - imbuf.at(imbuf.size() - 1);
        //cv::Mat frame_add = (imbuf.at(0) + imbuf.at(imbuf.size() - 1)) / 2;
        cv::Mat frame_pre = imbuf.at(0).clone();
        cv::Mat frame_cur = imbuf.at(imbuf.size() - 1).clone();
        cv::Mat frame_sub = frame_pre - frame_cur;
        cv::Mat frame_add = (frame_pre + frame_cur) / 2;

        static cv::Mat dx, dy, dt;
        cv::filter2D(frame_pre, dx, CV_32FC1, param.kernel_dx, cv::Point(-1, -1), 0, cv::BORDER_REPLICATE);
        cv::filter2D(frame_pre, dy, CV_32FC1, param.kernel_dy, cv::Point(-1, -1), 0, cv::BORDER_REPLICATE);
        cv::divide(frame_sub, frame_add + 1e-3, dt);
        //        dt = frame_sub;

        static cv::Mat dydy, dydt, dxdx, dxdt, dxdy;
        static cv::Mat idydy, idydt, idxdx, idxdt, idxdy, idt;
        cv::multiply(dy, dy, dydy);
        cv::integral(dydy, idydy, CV_32FC1);
        cv::multiply(dy, dt, dydt);
        cv::integral(dydt, idydt, CV_32FC1);
        cv::multiply(dx, dx, dxdx);
        cv::integral(dxdx, idxdx, CV_32FC1);
        cv::multiply(dx, dt, dxdt);
        cv::integral(dxdt, idxdt, CV_32FC1);
        cv::multiply(dx, dy, dxdy);
        cv::integral(dxdy, idxdy, CV_32FC1);
        cv::integral(dt, idt, CV_32FC1);

        static cv::Mat localdx = cv::Mat::zeros(param.bbox.size(), 1, CV_32FC1);
        static cv::Mat localdy = cv::Mat::zeros(param.bbox.size(), 1, CV_32FC1);
        static cv::Mat localdt = cv::Mat::zeros(param.bbox.size(), 1, CV_32FC1);

        for (int i = 0; i < param.bbox.size(); i++) {
            int x1 = param.bbox.at(i).x;
            int x2 = param.bbox.at(i).x + param.bbox.at(i).width - 1;
            int y1 = param.bbox.at(i).y;
            int y2 = param.bbox.at(i).y + param.bbox.at(i).height - 1;

            float sum_dydt = idydt.at<float>(y2 + 1, x2 + 1) + idydt.at<float>(y1, x1) - idydt.at<float>(y2 + 1, x1) -
                             idydt.at<float>(y1, x2 + 1);
            float sum_dydy = idydy.at<float>(y2 + 1, x2 + 1) + idydy.at<float>(y1, x1) - idydy.at<float>(y2 + 1, x1) -
                             idydy.at<float>(y1, x2 + 1);
            float sum_dxdt = idxdt.at<float>(y2 + 1, x2 + 1) + idxdt.at<float>(y1, x1) - idxdt.at<float>(y2 + 1, x1) -
                             idxdt.at<float>(y1, x2 + 1);
            float sum_dxdx = idxdx.at<float>(y2 + 1, x2 + 1) + idxdx.at<float>(y1, x1) - idxdx.at<float>(y2 + 1, x1) -
                             idxdx.at<float>(y1, x2 + 1);
            float sum_dxdy = idxdy.at<float>(y2 + 1, x2 + 1) + idxdy.at<float>(y1, x1) - idxdy.at<float>(y2 + 1, x1) -
                             idxdy.at<float>(y1, x2 + 1);
            float sum_dt = idt.at<float>(y2 + 1, x2 + 1) + idt.at<float>(y1, x1) - idt.at<float>(y2 + 1, x1) -
                           idt.at<float>(y1, x2 + 1);

            float ux =
                    (-sum_dxdy * sum_dydt + sum_dydy * sum_dxdt) / (sum_dxdx * sum_dydy - sum_dxdy * sum_dxdy + 1e-6);
            float uy =
                    (-sum_dxdy * sum_dxdt + sum_dxdx * sum_dydt) / (sum_dxdx * sum_dydy - sum_dxdy * sum_dxdy + 1e-6);

            localdx.at<float>(i, 0) = ux;
            localdy.at<float>(i, 0) = uy;
            localdt.at<float>(i, 0) = 100 * sum_dt / param.bbox.at(i).area();
        }

        return std::vector < cv::Mat > {localdx, localdy, localdt};
    }
}


cv::Mat breath::combineXY(const cv::Mat &trace_dx, const cv::Mat &trace_dy) {
    static cv::Mat trace_dx_avg, trace_dy_avg;
    cv::reduce(trace_dx, trace_dx_avg, 1, cv::REDUCE_AVG);
    cv::reduce(trace_dy, trace_dy_avg, 1, cv::REDUCE_AVG);

    static cv::Mat trace_dx_avg_mat, trace_dy_avg_mat;
    cv::repeat(trace_dx_avg, 1, trace_dx.cols, trace_dx_avg_mat);
    cv::repeat(trace_dy_avg, 1, trace_dy.cols, trace_dy_avg_mat);

    static cv::Mat trace_dx_n, trace_dy_n;
    cv::subtract(trace_dx, trace_dx_avg_mat, trace_dx_n);
    cv::subtract(trace_dy, trace_dy_avg_mat, trace_dy_n);

    static cv::Mat trace_dxdy_prod;
    cv::multiply(trace_dx_n, trace_dy_n, trace_dxdy_prod);

    static cv::Mat trace_dxdy_prod_sum;
    cv::reduce(trace_dxdy_prod, trace_dxdy_prod_sum, 1, cv::REDUCE_SUM);

    static cv::Mat mask;
    cv::compare(trace_dxdy_prod_sum, 0, mask, cv::CMP_LT);

    cv::Mat sign = cv::Mat::ones(mask.rows, 1, CV_32FC1);
    sign.setTo(-1, mask);
    //std::cout << sign << std::endl;

    static cv::Mat sign_mat;
    cv::repeat(sign, 1, trace_dx.cols, sign_mat);

    static cv::Mat dx_signcorr;
    cv::multiply(sign_mat, trace_dx_n, dx_signcorr);

    cv::Mat S;
    cv::add(trace_dy_n, dx_signcorr, S);

    return S;
}

/*
cv::Mat breath::remove_avg_std(const cv::Mat& trace, float bias) {
    static cv::Mat trace_avg;
    cv::reduce(trace, trace_avg, 1, cv::REDUCE_AVG);

    static cv::Mat trace_avg_mat;
    cv::repeat(trace_avg, 1, trace.cols, trace_avg_mat);

    cv::Mat trace_n;
    cv::subtract(trace, trace_avg_mat, trace_n);

    static cv::Mat trace_pow;
    cv::pow(trace_n, 2, trace_pow);

    static cv::Mat trace_std;
    cv::reduce(trace_pow, trace_std, 1, cv::REDUCE_AVG);
    cv::sqrt(trace_std, trace_std);
    cv::add(trace_std, bias, trace_std);

    static cv::Mat trace_std_mat;
    cv::repeat(trace_std, 1, trace.cols, trace_std_mat);

    cv::divide(trace_n, trace_std_mat, trace_n);

    return trace_n;
}
*/

cv::Mat breath::remove_avg_std(const cv::Mat &trace, float bias) {
    cv::Mat trace_n;

    for (int i = 0; i < trace.rows; i++) {
        cv::Scalar avg, stddev;
        cv::meanStdDev(trace.row(i), avg, stddev);
        trace_n.push_back((trace.row(i) - avg[0]) / (stddev[0] + bias));
//        cv::Mat tmp = (trace.row(i) - avg[0]) / (stddev[0] + bias);
//        tmp.copyTo(trace_n.row(i));

        //trace_n.push_back(( )); /// (stddev[0] + bias)
        //trace_n.push_back(trace.row(i));
        //trace_n.push_back((trace.row(i) - avg[0]) / (stddev[0] + bias));
    }

    return trace_n;
}


void breath::show_mask(const cv::Mat weight) {
    double st = (double) cv::getTickCount();
    cv::Mat heatmap = cv::Mat::zeros(param.frame_size, CV_32FC1);
    cv::Mat accumap = cv::Mat::zeros(param.frame_size, CV_32FC1);
    for (int i = 0; i < param.bbox.size(); i++) {
        cv::add(heatmap(param.bbox.at(i)), cv::Scalar(weight.at<float>(i, 0)), heatmap(param.bbox.at(i)));
        cv::add(accumap(param.bbox.at(i)), cv::Scalar(1), accumap(param.bbox.at(i)));
    }
    double en = (double) cv::getTickCount();
    double T = (en - st) / cv::getTickFrequency();

    cv::divide(heatmap, accumap + 1e-6, heatmap);

    cv::normalize(heatmap, heatmap, 0, 255, cv::NORM_MINMAX, CV_32FC1);
    heatmap.convertTo(heatmap, CV_8UC1);
    cv::applyColorMap(heatmap, heatmap, cv::COLORMAP_JET);

    if (param.motion_flag == true)
        cv::putText(heatmap, "motion", cv::Point(10, 10), 1, 1, cv::Scalar(255));

    cv::imshow("heatmap", heatmap);
    cv::waitKey(1);
}

void bandpass(cv::Mat &trace, const float lowband, const float higband) {
    cv::Mat fft;
    cv::Mat tmp[2] = {trace, cv::Mat::zeros(trace.size(), trace.type())};
    cv::merge(tmp, 2, fft);
    cv::dft(fft, fft, cv::DFT_SCALE + cv::DFT_COMPLEX_OUTPUT + cv::DFT_ROWS);

    cv::Mat fft_band = cv::Mat::zeros(fft.size(), CV_32FC2);
    fft.colRange(lowband, higband).copyTo(fft_band.colRange(lowband, higband));
    cv::dft(fft_band, trace, cv::DFT_SCALE + cv::DFT_REAL_OUTPUT + cv::DFT_ROWS + cv::DFT_INVERSE);

    // release
    tmp->release();
}

void breath::overlap_add(const cv::Mat &val, cv::Mat &buf, int &len) {
    if (val.empty()) return;

    if (buf.empty()) {
        val.copyTo(buf);
    } else {
        temp_buf.create(buf.rows, buf.cols + 1, buf.type());
        //cv::hconcat(buf, cv::Mat::zeros(1, 1, CV_32FC1), temp_buf);
        cv::hconcat(buf, val.col(val.cols - 1), temp_buf);
        buf = temp_buf;

        if (buf.cols > len) {
            buf.colRange(1, buf.cols).copyTo(buf);
        }
        cv::add(buf.colRange(buf.cols - val.cols, buf.cols), val, buf.colRange(buf.cols - val.cols, buf.cols));
        cv::divide(buf.colRange(buf.cols - val.cols, buf.cols), 2, buf.colRange(buf.cols - val.cols, buf.cols));
    }
}


cv::Mat breath::gen_breath_trace(const cv::Mat &dx, const cv::Mat &dy) {
    update_buf(dx, localtrace_shift_dx, param.motion_len, 1); // option: 0-concat, 1-cumsum, 2-overlap-add
    update_buf(dy, localtrace_shift_dy, param.motion_len, 1); // option: 0-concat, 1-cumsum, 2-overlap-add

    // detrend and denoise
    if (localtrace_shift_dx.cols == param.motion_len) {
        // Option 3: STD mat based
        cv::Mat localtrace_shift = combineXY(localtrace_shift_dx, localtrace_shift_dy);

        // remove non-respiratory components
        detrend(localtrace_shift, param.detrend_mat);
         bandpass(localtrace_shift, 1, 15);

        if (param.motion_flag == true) {
            localtrace_shift = localtrace_shift * 0.0001;
        }

//        update_buf(localtrace_shift, localtrace_resp, param.localtrace_resp_len, 2); // option: 0-concat, 1-cumsum, 2-overlap-add
        overlap_add(localtrace_shift, localtrace_resp, param.localtrace_resp_len);
    }


    if (localtrace_resp.cols == 0) {
        return cv::Mat();
    }

    /*
    if (motion_flag == true)
    {
        cv::Mat localtrace_sel_n = remove_avg_std(localtrace_resp, 1);

        cv::Mat breath_trace;
        cv::reduce(localtrace_resp, breath_trace, 0, cv::REDUCE_AVG, CV_32FC1);

        return breath_trace;
    }
    */

    // normalize local signals
    cv::Mat localtrace_sel_n = remove_avg_std(localtrace_resp, 1);
    //cv::Mat localtrace_sel_n = localtrace_resp.clone(); // remove_avg_std(localtrace_resp, 1);

    // correct sign
    cv::Mat ref_corr;
    if (!breath_trace_ref.empty()) {
        cv::gemm(localtrace_sel_n, breath_trace_ref, 1, cv::Mat(), 0, ref_corr, cv::GEMM_2_T);
    } else {
        ref_corr = cv::Mat::ones(localtrace_sel_n.rows, 1, CV_32FC1);
    }

    cv::normalize(ref_corr, weight, 1, 0, cv::NORM_L2);

    // generate weights
    if (global_weight.empty()) {
        weight.copyTo(global_weight);
    } else {
        global_weight = 0.9 * global_weight + 0.1 * weight;
        cv::normalize(global_weight, global_weight, 1, 0, cv::NORM_L2);
    }

    // rank boxes
    cv::Mat rank;
    cv::sortIdx(global_weight, rank, cv::SORT_EVERY_COLUMN + cv::SORT_DESCENDING);

    cv::Mat breath_trace = cv::Mat::zeros(1, localtrace_sel_n.cols, CV_32FC1);

    for (int i = 0; i < param.topK; i++) {
        breath_trace = breath_trace + localtrace_sel_n.row(rank.at<int>(i, 0));
    }
    breath_trace = breath_trace / param.topK;

    //show_mask(global_weight);
    // generate breath trace
    // cv::Mat breath_trace;
    // cv::gemm(global_weight, localtrace_sel_n, 1, cv::Mat(), 0, breath_trace, cv::GEMM_1_T);

    // normalize combined signal
    breath_trace = remove_avg_std(breath_trace, 0);

    // update reference breath
    if (breath_trace.cols == param.localtrace_resp_len) {
        cv::hconcat(breath_trace.colRange(1, breath_trace.cols), cv::Mat::zeros(1, 1, CV_32FC1), breath_trace_ref);
    } else {
        cv::hconcat(breath_trace, cv::Mat::zeros(1, 1, CV_32FC1), breath_trace_ref);
    }

    return breath_trace;
}

int rest_count = 0;

float breath::gen_activity_trace(const cv::Mat &localdt) {
    // update activity traces
    update_buf(localdt, localtrace_acti, param.localtrace_acti_len, 1); // option: 0-concat, 1-cumsum, 2-overlap-add

    // energy per trace
    cv::Mat energy = cv::Mat(localtrace_acti.rows, 1, CV_32FC1);
    for (int i = 0; i < localtrace_acti.rows; i++) {
        cv::Scalar avg, stddev;
        cv::meanStdDev(localtrace_acti.row(i), avg, stddev);
        energy.at<float>(i, 0) = (float) stddev.val[0];
    }

    // sort energy (max to min)
    cv::Mat energy_sort;
    cv::sort(energy, energy_sort, cv::SORT_DESCENDING + cv::SORT_EVERY_COLUMN);

    // topK 10% average energy [0, 10]
    int topK = (int) (0.5 * energy_sort.rows);
    float energy_topK = (float) cv::mean(energy_sort.rowRange(0, topK))[0];
    //    float activity_tmp = 0.5 * (cv::exp(std::sqrt(energy_topK)) - 1);
    float activity_tmp = std::sqrt(energy_topK);

    activity_tmp = activity_tmp > param.max_activity ? 10 : activity_tmp;

    // temporal average
    update_buf(cv::Mat(1, 1, CV_32FC1, (float) activity_tmp), globaltrace_activity, param.globaltrace_activity_len,
               0); // option: 0-concat, 1-cumsum, 2-overlap-add

    float activity = (float) cv::mean(globaltrace_activity).val[0];
   motion = (float) cv::mean(globaltrace_activity).val[0];
    // motion flag
    //param.motion_flag = activity > 5 ? true : false;
    if (activity > 5) {
        param.motion_flag = true;
        rest_count = 0;
    } else {
        if (rest_count == param.fps * 3) {
            param.motion_flag = false;
        } else {
            rest_count++;
        }
    }

    return activity;
}

void breath::detrend(cv::Mat &trace, const cv::Mat &A) {
    cv::gemm(trace, A, 1, cv::Mat(), 0, trace);
}

float calc_array_med(std::vector<float> data) {
    // Sort the vector to find the median
    std::sort(data.begin(), data.end());

    size_t size = data.size();
    if (size == 0) {
        return 0.0; // Or throw an exception for an empty vector
    }

    if (size % 2 == 1) {
        // Odd number of elements, median is the middle element
        return data[size / 2];
    } else {
        // Even number of elements, median is the average of the two middle elements
        return (data[size / 2 - 1] + data[size / 2]) / 2.0;
    }
}

float calc_array_std(const std::vector<float> &data) {
    size_t size = data.size();
    if (size <= 1) {
        return 0.0; // Standard deviation is 0 for 0 or 1 element
    }

    // Calculate the mean
    double sum = std::accumulate(data.begin(), data.end(), 0.0);
    double mean = sum / size;

    // Calculate the sum of squared differences from the mean
    double squaredDiffSum = 0.0;
    for (double val: data) {
        squaredDiffSum += std::pow(val - mean, 2);
    }

    // Calculate the variance (sample standard deviation uses n-1, population uses n)
    // Here, we use the sample standard deviation formula (dividing by size - 1)
    double variance = squaredDiffSum / (size - 1);

    // Standard deviation is the square root of the variance
    return std::sqrt(variance);
}

std::vector<float> breathrate_array;

int breath::calc_breathrate2(const cv::Mat &breath_trace, const float &activity) {
    if (breath_trace.empty()) return 0;

    // zero mean
    cv::Mat breath_trace_n;
    cv::subtract(breath_trace, cv::mean(breath_trace), breath_trace_n);

    // hanning windowing
    cv::Mat breath_trace_hann;
    if (breath_trace_n.cols == param.hann.cols) {
        cv::multiply(breath_trace_n, param.hann, breath_trace_hann);
    } else {
        breath_trace_hann = breath_trace_n.clone();
    }

    // zero padding
    cv::Mat breath_trace_zp;
    cv::hconcat(breath_trace_hann,
                cv::Mat::zeros(breath_trace_hann.rows, param.fps * 60 - breath_trace_hann.cols, CV_32FC1),
                breath_trace_zp);

    // spectrum
    cv::Mat spec = gen_spectrum(breath_trace_zp);

    // breath rate
    int breathrate = -1;
    double maxval = 0;
    cv::minMaxIdx(spec.t(), 0, &maxval, 0, &breathrate);

    // check and update buffer
    if (breathrate >= param.min_breathrate && breathrate <= param.max_breathrate && maxval > 0.01 &&
        param.motion_flag == false) {
        breathrate_array.push_back((float) breathrate);

        if (breathrate_array.size() == param.globaltrace_resprate_len) {
            breathrate_array.erase(breathrate_array.begin());
        }
    } else {
        breathrate = 0;
    }

    // check breathrate
    if (breathrate_array.size() > 2) {
        float br_med = calc_array_med(breathrate_array);
        float br_std = calc_array_std(breathrate_array);

        if (((float) breathrate > (br_med + 3 * br_std)) || ((float) breathrate < (br_med - 3 * br_std))) {
            breathrate = static_cast<int>(br_med);
        }
    }

    return breathrate;
}

int breath::calc_breathrate(const cv::Mat &breath_trace, const float &activity) {

    if (breath_trace.empty()) return 0;

    // zero mean
    cv::Mat breath_trace_n;
    cv::subtract(breath_trace, cv::mean(breath_trace), breath_trace_n);

    // hanning windowing
    cv::Mat breath_trace_hann;
    cv::multiply(breath_trace_n, param.hann, breath_trace_hann);

    // zero padding
    cv::Mat breath_trace_zp;
    cv::hconcat(breath_trace_hann,
                cv::Mat::zeros(breath_trace_hann.rows, param.fps * 60 - breath_trace_hann.cols, CV_32FC1),
                breath_trace_zp);

    // spectrum
    cv::Mat spec = gen_spectrum(breath_trace_zp);

    // breath rate
    int breathrate = -1;
    double maxval = 0;
    cv::minMaxIdx(spec.t(), 0, &maxval, 0, &breathrate);

    // breath quality
//    float quality = (float) maxval;

    int avg_in_max_bin = 0;
    int bins_above_10_count = 0;
    float stdev = 0;
    // check and update buffer
    if (breathrate >= param.min_breathrate && breathrate <= param.max_breathrate) // || quality > qual_thr)
    {
        if (activity > param.activity_thr_low && activity < param.activity_thr_hig)
            update_buf(cv::Mat(1, 1, CV_32FC1, (float) breathrate), globaltrace_resprate,
                       param.globaltrace_resprate_len, 0);// option: 0-concat, 1-cumsum, 2-overlap-add

        if (globaltrace_resprate.empty()) {
            breathrate = 0;
            return breathrate;
        }
        /********************  BEGIN  直方图峰值检测  ********************/
        int bins = 94;
        cv::Mat hist;
        int histSize[] = {bins};
        float brRange[] = {float(param.min_breathrate), float(param.max_breathrate)};
        const float *ranges[] = {brRange};
        // 计算呼吸值直方图
        cv::calcHist(&globaltrace_resprate, 1, 0, cv::Mat(), hist, 1, histSize, ranges);

        // 找到最大 bin（呼吸值出现最多的区间）
        int maxBinIndex = std::max_element(hist.begin<float>(), hist.end<float>()) - hist.begin<float>();

        // 计算该 bin 对应的心率区间
        int maxBinRangeStart = cvRound(brRange[0] + maxBinIndex * (brRange[1] - brRange[0]) / bins);
        int maxBinRangeEnd = cvRound(brRange[0] + (maxBinIndex + 1) * (brRange[1] - brRange[0]) / bins);

        // 计算该区间的平均值
        std::vector<float> values_in_max_bin;
        for (int i = 0; i < globaltrace_resprate.cols; ++i) {
            float value = globaltrace_resprate.at<float>(0, i);
            if (value >= maxBinRangeStart && value <= maxBinRangeEnd) {
                values_in_max_bin.push_back(value);
            }
        }

        if (!values_in_max_bin.empty()) {
            avg_in_max_bin = std::accumulate(values_in_max_bin.begin(), values_in_max_bin.end(), 0.0f) /
                             values_in_max_bin.size();
        }

        std::unordered_map<int, int> peak_counts;
        // 遍历直方图，统计各 bin 计数，只有当计数大于 10 时才计入峰值检测
        for (int i = 0; i < bins; i++) {
            int bin_value = cvRound(brRange[0] + i * (brRange[1] - brRange[0]) / bins);
            int bin_count = cvRound(hist.at<float>(i));

            if (bin_count > 10) {  // 当前簇的计数
                peak_counts[bin_value] += bin_count;
                bins_above_10_count++;
            }
        }
        stdev = calculateWeightedStd(peak_counts);
    }
    /********************  END  直方图峰值检测  ********************/
    if (globaltrace_resprate.empty() || stdev > param.rate_activity_thr)
        breathrate = 0;
    else
        breathrate = avg_in_max_bin;

    if (activity <= param.activity_thr_low) // no-subject case
    {
        breathrate = 0;
        globaltrace_resprate = cv::Mat();
    }
    return breathrate;
}

cv::Mat breath::gen_spectrum(const cv::Mat &trace) {
    cv::Mat fft, fft_mag;
    cv::Mat tmp[2] = {trace, cv::Mat::zeros(trace.size(), trace.type())};
    cv::merge(tmp, 2, fft);
    cv::dft(fft, fft, cv::DFT_SCALE + cv::DFT_COMPLEX_OUTPUT + cv::DFT_ROWS);

    cv::split(fft.colRange(0, floor(fft.cols / 2) - 1), tmp);
    cv::magnitude(tmp[0], tmp[1], fft_mag);

    return fft_mag;
}

//void breath::update_buf(const cv::Mat& val, cv::Mat& buf, int& len, int option) // option: 0-concat, 1-cumsum, 2-overlap-add
//{
//    if (val.empty()) return;
//
//    if (buf.empty())
//    {
//        val.copyTo(buf);
//    }
//    else
//    {
//        if (option == 0) // only concatenate
//        {
//            if (buf.cols < len) {
//                cv::hconcat(buf, val.col(val.cols - 1), buf);
//            }
//            else {
//                buf.colRange(1, buf.cols).copyTo(buf.colRange(0, buf.cols - 1)); // 左移数据 (1 to L -> 0 to L-1)
//                val.col(val.cols - 1).copyTo(buf.col(buf.cols - 1)); // 更新最后一列
//            }
//        }
//
//        if (option == 1) // cumsum
//        {
//            if (buf.cols < len) {
//                cv::hconcat(buf, buf.col(buf.cols - 1) + val.col(val.cols - 1), buf); // cumsum
//            }
//            else {
//                static cv::Mat tmp;
//                cv::add(buf.col(buf.cols - 1), val.col(val.cols - 1), tmp);
//                buf.colRange(1, buf.cols).copyTo(buf.colRange(0, buf.cols - 1)); // 左移数据 (1 to L -> 0 to L-1)
//                tmp.copyTo(buf.col(buf.cols - 1)); // 更新最后一列
//            }
//        }
//
//        if (option == 2) // overlap-add
//        {
//            if (buf.cols < len) {
//                cv::hconcat(buf, val.col(val.cols - 1), buf);
//            }
//            else {
//                buf.colRange(1, buf.cols).copyTo(buf.colRange(0, buf.cols - 1)); // 左移数据 (1 to L -> 0 to L-1)
//                val.col(val.cols - 1).copyTo(buf.col(buf.cols - 1)); // 更新最后一列
//            }
//
//            cv::add(buf.colRange(buf.cols - val.cols, buf.cols), val, buf.colRange(buf.cols - val.cols, buf.cols));
//            //cv::divide(buf.colRange(buf.cols - val.cols, buf.cols), 2, buf.colRange(buf.cols - val.cols, buf.cols));
//        }
//    }
//}

void
breath::update_buf(const cv::Mat &val, cv::Mat &buf, int &len, int option) // option: 0-concat, 1-cumsum, 2-overlap-add
{
    if (val.empty()) return;

    if (buf.empty()) {
        val.copyTo(buf);
    } else {
        if (option == 0) // only concatenate
        {
            if (buf.cols < len) {
                cv::hconcat(buf, val.col(val.cols - 1), buf);
            } else {
                cv::hconcat(buf.colRange(1, buf.cols), val.col(val.cols - 1), buf);
            }
        }

        if (option == 1) // cumsum
        {
            if (buf.cols < len) {
                cv::hconcat(buf, buf.col(buf.cols - 1) + val.col(val.cols - 1), buf); // cumsum
            } else {
                cv::hconcat(buf.colRange(1, buf.cols), buf.col(buf.cols - 1) + val.col(val.cols - 1), buf); // cumsum
            }
        }

        if (option == 2) // overlap-add
        {
            if (buf.cols < len) {
                cv::hconcat(buf, val.col(val.cols - 1), buf);
            } else {
                cv::hconcat(buf.colRange(1, buf.cols), val.col(val.cols - 1), buf);
            }

            cv::add(buf.colRange(buf.cols - val.cols, buf.cols), val,
                    buf.colRange(buf.cols - val.cols, buf.cols));
            cv::divide(buf.colRange(buf.cols - val.cols, buf.cols), 2,
                       buf.colRange(buf.cols - val.cols, buf.cols));
        }
    }

}


void breath::modify_breathshape(cv::Mat &trace) {
    if (trace.empty()) return;

    float a = 4; //2;
    cv::Mat shape;
    cv::pow(trace, 2, shape);
    cv::divide(1 + (a * a), 1 + (a * a) * shape, shape);
    cv::pow(shape, 0.5, shape);
    cv::multiply(trace, shape, trace);
}

void breath::gen_bbox(const int &frame_width, const int &frame_height, std::vector <cv::Rect> &bbox) {
    std::vector<int> x_range = std::vector < int > {0, frame_width};
    std::vector<int> y_range = std::vector < int > {0, frame_height};

    for (int i = 0; i < param.bbox_size.size(); i++) {
        for (int x = x_range.at(0);
             x <= x_range.at(1) - param.bbox_size.at(i); x = x +
                                                             floor(param.bbox_size.at(i) * param.bbox_step.at(i))) {
            for (int y = y_range.at(0); y <= y_range.at(1) - param.bbox_size.at(i); y = y +
                                                                                        floor(param.bbox_size.at(
                                                                                                i) *
                                                                                              param.bbox_step.at(
                                                                                                      i))) {
                bbox.push_back(cv::Rect(x, y, param.bbox_size.at(i), param.bbox_size.at(i)));
            }
        }
    }
}

cv::Mat breath::createA(const int &framelen, const float &lambda) {
    cv::Mat D = cv::Mat::zeros(framelen - 2, framelen, CV_32FC1);

    for (int y = 0; y < D.rows; y++) {
        for (int x = 0; x < D.cols; x++) {
            if (y == x) D.at<float>(y, x) = 1;
            if (y == x - 1) D.at<float>(y, x) = -2;
            if (y == x - 2) D.at<float>(y, x) = 1;
        }
    }

    cv::Mat I = cv::Mat::eye(framelen, framelen, CV_32FC1);

    cv::Mat DD;
    cv::gemm(D, D, (float) (lambda * lambda), cv::Mat(), 0, DD, cv::GEMM_1_T);

    cv::Mat IDD;
    cv::add(I, DD, IDD);

    cv::Mat A = IDD.inv(cv::DECOMP_SVD); // cv::subtract(I, IDD.inv(cv::DECOMP_SVD), A);

    return A;
}

cv::Mat breath::createC(const int &framelen, const float &lambda_low, const float &lambda_hig) {
    cv::Mat A_low = createA(framelen, lambda_low);
    cv::Mat A_hig = createA(framelen, lambda_hig);

    cv::Mat I = cv::Mat::eye(framelen, framelen, CV_32FC1);

    cv::Mat C;
    cv::gemm(A_low, I - A_hig, 1, cv::Mat(), 0, C); // C = B * (eye(L) - A);
    return C;
}

cv::Mat breath::create_hann(int &size) {
    cv::Mat hann = cv::Mat(1, size, CV_32FC1);

    for (int i = 0; i < size; i++) {
        hann.at<float>(0, i) = 0.5 * (1 - cos((float) 2 * 3.14159265358979323846f * i / ((float) size - 1)));
    }

    return hann;
}

void breath::concatenate(const cv::Mat &trace, std::vector<float> &breath_signal, const int &len) {
    if (trace.empty()) return;

    if (breath_signal.empty()) {
        breath_signal.assign((float *) trace.datastart, (float *) trace.dataend);
    } else {
        breath_signal.push_back(trace.at<float>(0, trace.cols - 1));
    }

    if (breath_signal.size() > len) {
        breath_signal.erase(breath_signal.begin());
    }
}

void breath::concatenate(const float &activity, std::vector<float> &activity_signal, const int &len) {
    activity_signal.push_back(activity);

    if (activity_signal.size() > len) {
        activity_signal.erase(activity_signal.begin());
    }
}

void breath::reset() {
    localtrace_shift_dx = cv::Mat();
    localtrace_shift_dy = cv::Mat();
    localtrace_resp = cv::Mat();
    localtrace_acti = cv::Mat();
    globaltrace_resprate = cv::Mat();
    globaltrace_activity = cv::Mat();
    breath_trace_ref = cv::Mat();
}

cv::Mat breath::plot_signal(const cv::Mat im, const std::vector<float> breath_signal) {
    cv::Mat result;
    cv::Mat panel;
    if (breath_signal.empty()) {
        panel = cv::Mat::ones(floor(im.rows / 2), im.cols, CV_8UC3);
        cv::vconcat(im, panel, result);

        return result;
    } else {
        // define parameters
        int limit = 450, H = floor(im.rows / 2), W = im.cols;

        int x_offset = breath_signal.size() < limit ? 0 : breath_signal.size() - limit;
        float x_scale = (float) W / limit;

        float y_max = *max_element(breath_signal.begin() + x_offset, breath_signal.end());
        float y_min = *min_element(breath_signal.begin() + x_offset, breath_signal.end());
        float y_offset = 20;
        float y_scale = ((float) H - 2 * y_offset) / (y_max - y_min + 0.00001);

        cv::Mat panel = cv::Mat(H, W, CV_8UC3, cv::Scalar(255, 255, 255));

        for (int idx = x_offset; idx < breath_signal.size() - 1; idx++) {
            cv::Point2f pt1((idx - x_offset) * x_scale, (y_max - breath_signal[idx]) * y_scale + y_offset);
            cv::Point2f pt2((idx - x_offset + 1) * x_scale, (y_max - breath_signal[idx + 1]) * y_scale + y_offset);
            cv::line(panel, pt1, pt2, cv::Scalar::all(0), 2, 8, 0);
        }

        cv::Mat result;
        cv::vconcat(im, panel, result);

        return result;
    }
}


float breath::calculateWeightedStd(const std::unordered_map<int, int> &peak_counts) {
    if (peak_counts.empty()) return 0.0f;

    float sum = 0, sum_sq = 0;
    int total_count = 0;

    for (const auto &peak: peak_counts) {
        int value = peak.first;
        int count = peak.second;
        sum += value * count;
        sum_sq += value * value * count;
        total_count += count;
    }

    float mean = sum / total_count;
    float variance = (sum_sq / total_count) - (mean * mean);

    return std::sqrt(variance);
}