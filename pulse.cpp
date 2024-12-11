#include "pulse.h"

pulse::pulse(const cv::Size frame_size, const int fps)
{
    param.fps = fps;
    param.frame_size = frame_size;
    param.win_len = fps * 3; // 3 sec//4sec
    param.rate_len = fps * 10; // 10 sec;
    param.live_len = fps * 5;
    param.snr_threshold = 0.55;
    param.ratio_threshold = 0.1; // 新增的比例阈值
    gen_bbox(frame_size.width, frame_size.height, bbox);
    hann = create_hann(param.rate_len);
}



pulse_info pulse::detect(const cv::Mat rgb, const cv::Rect faceroi, const bool night_flag)
{
    pulse_info pi;

    // generate spatial mean
    cv::Mat rgb_triplet = gen_color_triplet(rgb, bbox);

    // generate temporal traces
    concatenate(rgb_triplet, rgb_trace, param.win_len);

    //*******************************测试******************************************/


//    // 使用cv::Mat::zeros创建零矩阵
//    cv::Mat cvMat = cv::Mat::zeros(cv::Size(3, 3), CV_32FC1);
//    std::vector <cv::Rect> bbox;
//    // 使用mxu::Mat::zeros创建零矩阵
//    mxu::Mat mxuMat = mxu::Mat::zeros(mxu::Size(3,3),CV_32FC1);
//    // 打印mxu::integral的输出
//    std::cout << "mxu:: output: " << std::endl;
//    for (int i = 0; i < mxuMat.rows; ++i) {
//        for (int j = 0; j < mxuMat.cols; ++j) {
//            std::cout << mxuMat.at<int>(i, j) << " ";
//        }
//        std::cout << std::endl;
//    }
//
//    // 打印cv::integral的输出
//    std::cout << "cv:: output: " << std::endl;
//    for (int i = 0; i < cvMat.rows; ++i) {
//        for (int j = 0; j < cvMat.cols; ++j) {
//            std::cout << cvMat.at<int>(i, j) << " ";
//        }
//        std::cout << std::endl;
//    }


    // 定义 cv::Mat 输入矩阵
    // 定义两个输入矩阵
//    cv::Mat input1 = (cv::Mat_<float>(1, 9) << 10, 20, 30, 40, 50, 60, 70, 80, 90);
//    cv::Mat input2 = (cv::Mat_<float>(1, 9) << 1, 2, 3, 4, 5, 6, 7, 8, 9);

//    mxu::Mat_<float> mxu_input1(1, 9);
//    mxu_input1(0, 0) = 10;
//    mxu_input1(0, 1) = 20;
//    mxu_input1(0, 2) = 30;
//    mxu_input1(0, 3) = 40;
//    mxu_input1(0, 4) = 50;
//    mxu_input1(0, 5) = 60;
//    mxu_input1(0, 6) = 70;
//    mxu_input1(0, 7) = 80;
//    mxu_input1(0, 8) = 90;
//
//    mxu::Mat_<float> mxu_input2(1, 9);
//    mxu_input2(0, 0) = 1;
//    mxu_input2(0, 1) = 2;
//    mxu_input2(0, 2) = 3;
//    mxu_input2(0, 3) = 4;
//    mxu_input2(0, 4) = 5;
//    mxu_input2(0, 5) = 6;
//    mxu_input2(0, 6) = 7;
//    mxu_input2(0, 7) = 8;
//    mxu_input2(0, 8) = 9;
//
//
//    mxu::Mat_<float> mxu_output(1, 9);

//     mxu::Mat_<float> mxu_input1(3, 3);
//    mxu_input1(0, 0) = 10; mxu_input1(0, 1) = 20; mxu_input1(0, 2) = 30;
//    mxu_input1(1, 0) = 40; mxu_input1(1, 1) = 50; mxu_input1(1, 2) = 60;
//    mxu_input1(2, 0) = 70; mxu_input1(2, 1) = 80; mxu_input1(2, 2) = 90;
//
//    mxu::Mat_<float> mxu_input2(3, 3);
//    mxu_input2(0, 0) = 1; mxu_input2(0, 1) = 2; mxu_input2(0, 2) = 3;
//    mxu_input2(1, 0) = 4; mxu_input2(1, 1) = 5; mxu_input2(1, 2) = 6;
//    mxu_input2(2, 0) = 7; mxu_input2(2, 1) = 8; mxu_input2(2, 2) = 9;
//    mxu::Mat_<float> mxu_output(3, 3);
//    mxu::MatExpr expr1(mxu_input1);
//    mxu::MatExpr expr2(mxu_input2);
//    mxu::MatExpr result(mxu_output);
//    mxu::divide(expr1, expr2, result);



    // 打印mxu::integral的输出
//    std::cout << "mxu::output: " << std::endl;
//
//    for (int i = 0; i < mxu_output.rows; ++i) {
//        for (int j = 0; j < mxu_output.cols; ++j) {
//            std::cout << mxu_output.at<float>(i, j) << " ";
//        }
//        std::cout << std::endl;
//    }

//    mxu::Mat mxu_input1(input1);
//    mxu::Mat mxu_input2(input2);
//    std::cout << "mxu::output: " << std::endl;
//    cv::Mat out_mxu = mxu_input1.toCvMat();
//    for (int i = 0; i < mxu_input1.rows; ++i) {
//        for (int j = 0; j < mxu_input1.cols; ++j) {
//            std::cout << mxu_input1.at<int>(i, j) << " ";
//        }
//        std::cout << std::endl;
//    }

//    cv::Mat cv_out;
//    cv::Mat input = (cv::Mat_<float>(3, 3) << 1, 2, 3,
//            4, 5, 6,
//            7, 8, 9);
//
//    mxu::Mat mxu_input(input);
//    mxu::_InputArray mxu_In_Arr_input(mxu_input);
//    mxu::Mat mxu_output(cv_out);
//    mxu::_OutputArray mxu_Out_Arr_output(mxu_output);
//    mxu::integral(mxu_In_Arr_input,mxu_Out_Arr_output,-1);
//
//    cv::integral(input, cv_out, CV_32FC1);
//
//    // 打印mxu::integral的输出
//    std::cout << "mxu::integral output: " << std::endl;
//    cv::Mat out_mxu = mxu_output.toCvMat();
//    for (int i = 0; i < out_mxu.rows; ++i) {
//        for (int j = 0; j < out_mxu.cols; ++j) {
//            std::cout << out_mxu.at<int>(i, j) << " ";
//        }
//        std::cout << std::endl;
//    }
//
//    // 打印cv::integral的输出
//    std::cout << "cv::integral output: " << std::endl;
//    for (int i = 0; i < cv_out.rows; ++i) {
//        for (int j = 0; j < cv_out.cols; ++j) {
//            std::cout << cv_out.at<int>(i, j) << " ";
//        }
//        std::cout << std::endl;
//    }
//    // 创建mxu::Mat类型的矩阵
//    mxu::Mat mxu_input1(input1);
//    mxu::Mat mxu_input2(input2);
//    mxu::Mat mxu_output;
//    // 输出mxu::Mat矩阵的类型
//    std::cout << "mxu_input1 type: " << mxu_input1.type() << std::endl;
//    std::cout << "mxu_output type: " << mxu_output.type() << std::endl;
//
//    // 使用mxu::divide
//
//    mxu::divide(mxu_input1, mxu_input2, mxu_output);
//
//    // 使用cv::divide进行对比
//    cv::Mat cv_output;
//    cv::divide(input1, input2, cv_output);
//    // 打印mxu::divide的输出
//    std::cout << "mxu::divide output: " << std::endl;
//
//    for (int i = 0; i < mxu_output.rows; ++i) {
//        for (int j = 0; j < mxu_output.cols; ++j) {
//            std::cout << mxu_output.at<double>(i, j) << " ";
//        }
//        std::cout << std::endl;
//    }

//    // 打印cv::divide的输出
//    std::cout << "cv::divide output: " << std::endl;
//    for (int i = 0; i < cv_output.rows; ++i) {
//        for (int j = 0; j < cv_output.cols; ++j) {
//            std::cout << cv_output.at<double>(i, j) << " ";
//        }
//        std::cout << std::endl;
//    }

//    //OpenCV dft
//    cv::Mat output_cv;
//    auto start_cv = std::chrono::high_resolution_clock::now();
//    cv::dft(input, output_cv, cv::DFT_SCALE + cv::DFT_COMPLEX_OUTPUT+ cv::DFT_ROWS);
//    auto end_cv = std::chrono::high_resolution_clock::now();
//    auto duration_cv = std::chrono::duration_cast<std::chrono::microseconds>(end_cv - start_cv);
//    std::cout << "OpenCV dft : " << duration_cv.count() << "ms " << std::endl;
//
//    //mxu dft
//    auto start_mxu = std::chrono::high_resolution_clock::now();
//    mxu::dft(inputArray, outputArray, mxu::DFT_SCALE + mxu::DFT_COMPLEX_OUTPUT + mxu::DFT_ROWS);
//    auto end_mxu = std::chrono::high_resolution_clock::now();
//    auto duration_mxu = std::chrono::duration_cast<std::chrono::microseconds>(end_mxu - start_mxu);
//    std::cout << "mxu dft : " << duration_mxu.count() << " ms" << std::endl;
//
//    // 输出转换
//    output_mxu = outputArray.getMat();
//    cv::Mat cvMat = output_mxu.toCvMat();
//    std::cout<<"MXU:"<<cvMat<<std::endl;
//    std::cout<<"CV:"<<output_cv<<std::endl;
//    cv::Mat A = (cv::Mat_<float>(3, 3) << 1, 2, 3, 4, 5, 6, 7, 8, 9);
//    std::cout << "Matrix A (3x3):" << std::endl << A << std::endl;
//
//    // Step 2: 创建一个 3x1 列向量 B
//    cv::Mat B = (cv::Mat_<float>(3, 1) << 1, 2, 3);
//    std::cout << "Matrix B (3x1):" << std::endl << B << std::endl;
//
//    // Step 3: 将 A 和 B 转换为 mxu 的矩阵格式
//    mxu::Mat mxu_A(A);
//    mxu::Mat mxu_B(B);
//
//    // Step 4: 准备 mxu::gemm 输出矩阵 C (用于存储 A * B 的结果)
//    mxu::Mat mxu_C;
//    mxu::_OutputArray mxu_Out_C(mxu_C);
//
//    // Step 5: 使用 mxu::gemm 进行矩阵乘法
//    mxu::_InputArray mxu_In_A(mxu_A);
//    mxu::_InputArray mxu_In_B(mxu_B);
//
//    mxu::gemm(mxu_In_A, mxu_In_B, 1, mxu::Mat(), 0, mxu_Out_C);
//
//    // 将结果转换为 OpenCV 格式并输出
//    cv::Mat C = mxu_Out_C.getMat().toCvMat();
//    std::cout << "Result matrix C (A * B):" << std::endl << C << std::endl;
//
//    // Step 6: 创建一个 1x3 行向量 D
//    cv::Mat D = (cv::Mat_<float>(1, 3) << 1, 2, 3);
//    std::cout << "Matrix D (1x3):" << std::endl << D << std::endl;
//
//    // 将 D 转换为 mxu::Mat 格式
//    mxu::Mat mxu_D(D);
//
//    // 准备 mxu::gemm 输出矩阵 E (用于存储 D * A 的结果)
//    mxu::Mat mxu_E;
//    mxu::_OutputArray mxu_Out_E(mxu_E);
//
//    // 使用 mxu::gemm 进行矩阵乘法
//    mxu::_InputArray mxu_In_D(mxu_D);
//    mxu::gemm(mxu_In_D, mxu_In_A, 1, mxu::Mat(), 0, mxu_Out_E);
//
//    // 将结果转换为 OpenCV 格式并输出
//    cv::Mat E = mxu_Out_E.getMat().toCvMat();
//    std::cout << "Result matrix E (D * A):" << std::endl << E << std::endl;
/****************************************************************************************/

    // process
    if (rgb_trace.cols == param.win_len)
    {
//        cv::Mat rgb_trace_sel;
        cv::Mat ppg_bgr;

        if (bbox.size() > 0)
        {
            cv::Mat trace = extract_ppg(rgb_trace, night_flag);
            cv::Mat ppg_trace_bgr = trace;

            cv::Mat snr_bgr = gen_snr(ppg_trace_bgr);
            cv::Mat sort_idx_bgr;
            cv::sortIdx(snr_bgr, sort_idx_bgr, cv::SORT_DESCENDING + cv::SORT_EVERY_COLUMN);

            bbox_topK_bgr.clear();
            /********************Liveness Detection********************************/
            std::vector<int> valid_indices; // 用于存储满足条件的索引
            for (int i = 0; i < snr_bgr.rows; ++i)
            {
                // 判断每行的第一个元素是否大于信噪比阈值
                if (snr_bgr.at<float>(i, 0) > param.snr_threshold)
                {
                    valid_indices.push_back(i); // 如果满足条件，保存当前索引
                }
            }

            int num_valid_boxes = valid_indices.size(); // 获取满足条件的索引个数
            // 计算有效框的比例（有效框数 / 总框数）
            float ratio = static_cast<float>(num_valid_boxes) / bbox.size();

            ratio_trace.push_back(ratio); // 将当前的有效比例添加到跟踪列表
            // 如果跟踪列表长度超过设定值，则移除最早的一个比例
            if (ratio_trace.size() > param.live_len)
            {
                ratio_trace.erase(ratio_trace.begin());
            }

            // 计算跟踪列表中的比例的平均值作为平滑后的比例
            smoothed_ratio = std::accumulate(ratio_trace.begin(), ratio_trace.end(), 0.0f) / ratio_trace.size();

            /**************************************************************************/
            if (num_valid_boxes < sort_idx_bgr.rows)
            {
                cv::Mat ppg_sel_bgr;
                //int min_box = std::min(param.select_topK, num_valid_boxes);
                if (num_valid_boxes < 10) {
                    for (int i = 0; i < param.select_topK; i++)
                    {
                        ppg_sel_bgr.push_back(ppg_trace_bgr.row(sort_idx_bgr.at<int>(i, 0)));
                        bbox_topK_bgr.push_back(bbox.at(sort_idx_bgr.at<int>(i, 0))); // 将对应的边界框添加到 box_sel

                    }
                }
                else {
                    for (int i = 0; i < num_valid_boxes; ++i) {
                        ppg_sel_bgr.push_back(ppg_trace_bgr.row(valid_indices[i]));

                        bbox_topK_bgr.push_back(bbox.at(valid_indices[i]));
                    }
                }
                cv::reduce(ppg_sel_bgr, ppg_bgr, 0, cv::REDUCE_AVG);
            }
            else
            {
                cv::reduce(ppg_trace_bgr, ppg_bgr, 0, cv::REDUCE_AVG);
            }
            // normalize
            cv::Scalar avg, stddev;
            cv::meanStdDev(ppg_bgr, avg, stddev);
            ppg_bgr = (ppg_bgr - avg[0]) / (stddev[0]);
        }
        else
        {
            ppg_bgr = cv::Mat::zeros(1, rgb_trace.cols, CV_32FC1);
        }

        // overlap add
        overlap_add(ppg_bgr, PPG_bgr, param.rate_len);

        // calculate HR and Q
        int heartrate_bgr;
        float ppg_qual_bgr;

        calc_heartrate(PPG_bgr, heartrate_bgr, ppg_qual_bgr);

        pi.ppg_qual = ppg_qual_bgr;
        pi.heartrate = heartrate_bgr;
        pi.ppg_signal = (std::vector<float>)(PPG_bgr.reshape(1, 1));
    }

    return pi;
}

void pulse::concatenate(const cv::Mat val, cv::Mat& trace, int len)
{
    if (val.empty()) return; // 检查输入是否为空

    if (trace.empty())
    {
        val.copyTo(trace); // 初始化trace
    }
    else
    {
        if (trace.cols < len)
        {
            cv::hconcat(trace, val, trace); // 拼接新的列
        }
        else
        {
            // 如果trace已经有足够的列数，使用预分配的临时矩阵来避免频繁分配内存
            static cv::Mat temp(trace.rows, len, trace.type()); // 静态变量，预分配内存
            trace.colRange(1, trace.cols).copyTo(temp.colRange(0, len - 1)); // 左移数据
            val.copyTo(temp.col(len - 1)); // 添加新列
            temp.copyTo(trace); // 更新trace
        }
    }
}



cv::Mat pulse::gen_snr(const cv::Mat trace)
{
    cv::Mat fft, fft_mag;
    cv::Mat tmp[2] = { trace, cv::Mat::zeros(trace.size(), trace.type()) };
    cv::merge(tmp, 2, fft);

    mxu::Mat mxu_fft(fft);
    mxu::_InputArray in_fft(mxu_fft);
    mxu::Mat output_fft;  // 创建输出矩阵
    mxu::_OutputArray out_fft(output_fft);
    mxu::dft(in_fft,out_fft,mxu::DFT_SCALE+mxu::DFT_COMPLEX_OUTPUT+mxu::DFT_ROWS);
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



cv::Mat pulse::create_hann(int win_len)
{
    cv::Mat hann = cv::Mat(1, win_len, CV_32FC1);

    for (int i = 0; i < win_len; i++)
    {
        hann.at<float>(0, i) = 0.5 * (1 - cos((float)2 * (float)(3.14159265358979323846) * i / ((float)win_len - 1)));
    }

    return hann;
}

void pulse::gen_bbox(const int frame_width, const int frame_height, std::vector<cv::Rect>& bbox)
{
    std::vector<int> x_range = std::vector<int>{ 0, frame_width };
    std::vector<int> y_range = std::vector<int>{ 0, frame_height };

    for (int i = 0; i < param.bbox_size.size(); i++)
    {
        for (int x = x_range.at(0); x <= x_range.at(1) - param.bbox_size.at(i); x = x + floor(param.bbox_size.at(i) * param.bbox_step.at(i)))
        {
            for (int y = y_range.at(0); y <= y_range.at(1) - param.bbox_size.at(i); y = y + floor(param.bbox_size.at(i) * param.bbox_step.at(i)))
            {
                bbox.push_back(cv::Rect(x, y, param.bbox_size.at(i), param.bbox_size.at(i)));
            }
        }
    }

    x_range.clear();
    y_range.clear();
}

cv::Mat pulse::createA(const int framelen, const float lambda)
{
    cv::Mat D = cv::Mat::zeros(framelen - 2, framelen, CV_32FC1);

    for (int y = 0; y < D.rows; y++)
    {
        for (int x = 0; x < D.cols; x++)
        {
            if (y == x)		D.at<float>(y, x) = 1;
            if (y == x - 1) D.at<float>(y, x) = -2;
            if (y == x - 2) D.at<float>(y, x) = 1;
        }
    }

    cv::Mat I = cv::Mat::eye(framelen, framelen, CV_32FC1);

    cv::Mat DD;

    mxu::Mat mxu_D(DD);
    mxu::_InputArray in_mxu_D(mxu_D);
    mxu::Mat o_mxu_D;
    mxu::_OutputArray out_mxu_D(o_mxu_D);
    mxu::gemm(in_mxu_D,in_mxu_D,(float)(lambda * lambda),mxu::Mat(), 0, out_mxu_D, mxu::GEMM_1_T);
    o_mxu_D = out_mxu_D.getMat();
    DD = o_mxu_D.toCvMat();

    //cv::gemm(D, D, (float)(lambda * lambda), cv::Mat(), 0, DD, cv::GEMM_1_T);

    cv::Mat IDD;
    cv::add(I, DD, IDD);

    cv::Mat A = IDD.inv(cv::DECOMP_SVD); // cv::subtract(I, IDD.inv(cv::DECOMP_SVD), A);

    // release local variables
    D.release();
    I.release();
    DD.release();
    IDD.release();

    return A;
}

cv::Mat pulse::createC(const int framelen, const float lambda_low, const float lambda_hig)
{
    cv::Mat A_low = createA(framelen, lambda_low);
    cv::Mat A_hig = createA(framelen, lambda_hig);

    cv::Mat I = cv::Mat::eye(framelen, framelen, CV_32FC1);

    cv::Mat C;
    //cv::gemm(A_low, I - A_hig, 1, cv::Mat(), 0, C); // C = B * (eye(L) - A);

    mxu::Mat mxu_A_low(A_low);
    cv::Mat I_A_hig = I - A_hig;
    mxu::Mat mxu_I_A_hig(I_A_hig);

    mxu::_InputArray In_Arr_A_low(mxu_A_low);
    mxu::_InputArray In_Arr_I_A_hig(mxu_I_A_hig);

    mxu::Mat Out_mxu_C;  // 创建输出矩阵
    mxu::_OutputArray Out_Arr_C(Out_mxu_C);
    mxu::gemm(In_Arr_A_low,In_Arr_I_A_hig,1,mxu::Mat(),0,Out_Arr_C);
    Out_mxu_C =  Out_Arr_C.getMat();
    C = Out_mxu_C.toCvMat();
    /*
    cv::Mat C3 = cv::Mat(C.size(), CV_32FC3);
    cv::insertChannel(C, C3, 0);
    cv::insertChannel(C, C3, 1);
    cv::insertChannel(C, C3, 2);
    */

    I.release();
    A_low.release();
    A_hig.release();

    return C;
}

cv::Mat pulse::gen_color_triplet(const cv::Mat rgb, const std::vector<cv::Rect> bbox)
{
    if (rgb.empty())
    {
        return cv::Mat::zeros(bbox.size(), 1, CV_32FC3);//？这里接收一个空图什么情况会发生？
    }
    else
    {
        cv::Mat rgb_f;
        rgb.convertTo(rgb_f, CV_32FC3);

        cv::Mat rgb_int;
        cv::integral(rgb_f, rgb_int, CV_32FC3);

        cv::Mat rgb_triplet = cv::Mat::zeros(bbox.size(), 1, CV_32FC3);

        for (int i = 0; i < bbox.size(); i++)
        {
            int x1 = bbox.at(i).x; int x2 = bbox.at(i).x + bbox.at(i).width - 1;
            int y1 = bbox.at(i).y; int y2 = bbox.at(i).y + bbox.at(i).height - 1;

            rgb_triplet.at<cv::Vec3f>(i, 0) = get_bbox_sum(rgb_int, x1, y1, x2, y2);
        }

        return rgb_triplet;
    }
}

cv::Vec3f pulse::get_bbox_sum(const cv::Mat mat, int x1, int y1, int x2, int y2)
{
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


void normalize_dc(cv::Mat trace)
{
    cv::Mat trace_avg, trace_avg_mat;
    cv::reduce(trace, trace_avg, 1, cv::REDUCE_AVG);
    cv::repeat(trace_avg, 1, trace.cols, trace_avg_mat);
    cv::divide(trace, trace_avg_mat, trace);
}



cv::Mat pulse::extract_ppg(cv::Mat& rgb_trace, const bool night_flag)
{
    // Extract and preprocess color channels
    std::vector<cv::Mat> color_channels(3);

    for (int i = 0; i < 3; i++)
    {
        cv::extractChannel(rgb_trace, color_channels[i], i);
        normalize_dc(color_channels[i]); // Normalize DC component
        bandpass(color_channels[i], param.bandpassfilt); // Apply bandpass filter
    }

    // Initialize matrices for processing
    cv::Mat trace = cv::Mat::zeros(3, rgb_trace.cols, CV_32FC1);
    cv::Mat ppg_trace;

    // Process each row
    for (int i = 0; i < rgb_trace.rows; i++)
    {
        color_channels[0].row(i).copyTo(trace.row(0));
        color_channels[1].row(i).copyTo(trace.row(1));
        color_channels[2].row(i).copyTo(trace.row(2));
        cv::Mat ppg;

        if (night_flag)
        {

            // MEAN method
            cv::reduce(trace, ppg, 0, cv::REDUCE_AVG);
        }
        else
        {

            // PBV method
            double bias = 1e-8; // this parameter can be tuned
            cv::Mat A, B, C;
            mxu::Mat mxu_In_Mat_trace(trace);
            mxu::_InputArray mxu_In_Arr_trace(mxu_In_Mat_trace);
            mxu::Mat mxu_Out_Mat_A(A);
            mxu::_OutputArray mxu_Out_Arr_A(mxu_Out_Mat_A);
            mxu::gemm(mxu_In_Arr_trace,mxu_In_Arr_trace,1,mxu::Mat(),0,mxu_Out_Arr_A,mxu::GEMM_2_T);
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
            mxu::gemm(mxu_In_Arr_pbv_col,mxu_In_Arr_c_Inv,1,mxu::Mat(),0,mxu_Out_Arr_C);
            mxu_Out_Mat_C = mxu_Out_Arr_C.getMat();
            C = mxu_Out_Mat_C.toCvMat();

            //cv::gemm(pbv_col, c_Inv, 1, cv::Mat(), 0, C);


            mxu::Mat mxu_In_Mat_C(C);
            mxu::_InputArray mxu_In_Arr_C(mxu_In_Mat_C);
            mxu::Mat mxu_Out_Mat_ppg(ppg);
            mxu::_OutputArray mxu_Out_Arr_ppg(mxu_Out_Mat_ppg);
            mxu::gemm(mxu_In_Arr_C,mxu_In_Arr_trace,1,mxu::Mat(),0,mxu_Out_Arr_ppg);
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

    return  ppg_trace;
}

void pulse::overlap_add(const cv::Mat val, cv::Mat& buf, int len)
{
    if (val.empty()) return;

    if (buf.empty())
    {
        val.copyTo(buf);
    }
    else
    {
        //cv::hconcat(buf, cv::Mat::zeros(1, 1, CV_32FC1), buf);

        /*cv::Mat temp;
        cv::hconcat(buf, cv::Mat::zeros(1, 1, CV_32FC1), temp);
        buf = temp;*/

        temp_buf.create(buf.rows, buf.cols + 1, buf.type());
        cv::hconcat(buf, cv::Mat::zeros(1, 1, CV_32FC1), temp_buf);
        buf = temp_buf;

        if (buf.cols > len)
        {
            buf.colRange(1, buf.cols).copyTo(buf);
        }
        cv::add(buf.colRange(buf.cols - val.cols, buf.cols), val, buf.colRange(buf.cols - val.cols, buf.cols));
    }
}

void pulse::overlap_add(const std::vector<float> val, std::vector<float>& buf, int len)
{
    if (val.empty()) return;

    if (buf.empty())
    {
        buf = val;
    }
    else
    {
        buf.push_back(0);

        for (int i = 0; i < val.size(); i++)
        {
            buf.at(buf.size() - val.size() + i) += val.at(i);
        }

        if (buf.size() > len)
        {
            buf.erase(buf.begin());
        }
    }
}

void pulse::detrend(cv::Mat& trace, const cv::Mat A)
{
    cv::gemm(trace, A, 1, cv::Mat(), 0, trace);
}

cv::Mat pulse::plot_signal(const cv::Mat im, const std::vector<float> ppg_signal)
{
    cv::Mat result;
    cv::Mat panel;
    if (ppg_signal.empty())
    {
        panel = cv::Mat::ones(floor(im.rows / 2), im.cols, CV_8UC3);
        cv::vconcat(im, panel, result);

        return result;
    }
    else
    {
        // define parameters
        int limit = 200, H = floor(im.rows / 2), W = im.cols;

        int   x_offset = ppg_signal.size() < limit ? 0 : ppg_signal.size() - limit;
        float x_scale = (float)W / limit;

        float y_max = *max_element(ppg_signal.begin() + x_offset, ppg_signal.end());
        float y_min = *min_element(ppg_signal.begin() + x_offset, ppg_signal.end());
        float y_offset = 20;
        float y_scale = ((float)H - 2 * y_offset) / (y_max - y_min + 0.00001);

        panel = cv::Mat(H, W, CV_8UC3, cv::Scalar(255, 255, 255));

        for (int idx = x_offset; idx < ppg_signal.size() - 1; idx++)
        {
            cv::Point2f pt1((idx - x_offset) * x_scale, (y_max - ppg_signal[idx]) * y_scale + y_offset);
            cv::Point2f pt2((idx - x_offset + 1) * x_scale, (y_max - ppg_signal[idx + 1]) * y_scale + y_offset);
            cv::line(panel, pt1, pt2, cv::Scalar::all(0), 2, 8, 0);
        }

        //cv::Mat result;
        cv::vconcat(im, panel, result);

        return result;
    }
}

cv::Mat pulse::plot_heatmap(const cv::Mat frame, const cv::Mat heatmap)
{
    if (heatmap.empty())
    {
        return frame;
    }
    else
    {
        cv::Mat frame_heatmap;
        cv::normalize(heatmap, frame_heatmap, 0, 255, cv::NORM_MINMAX, CV_32FC1);
        frame_heatmap.convertTo(frame_heatmap, CV_8UC1);
        cv::applyColorMap(frame_heatmap, frame_heatmap, cv::COLORMAP_JET);

        cv::addWeighted(frame_heatmap, 0.75, frame, 0.25, 0, frame_heatmap);

        return frame_heatmap;
    }
}

void pulse::gen_heatmap_weight(const cv::Mat trace, cv::Mat& heatmap, cv::Mat& weight)
{
    cv::Mat trace_hann;
    cv::multiply(trace, hann_mat, trace_hann);

    cv::Mat fft, fft_mag;
    cv::Mat tmp[2] = { trace_hann, cv::Mat::zeros(trace_hann.size(), trace_hann.type()) };
    cv::merge(tmp, 2, fft);
    cv::dft(fft, fft, cv::DFT_SCALE + cv::DFT_COMPLEX_OUTPUT + cv::DFT_ROWS);

    cv::split(fft.colRange(0, floor(fft.cols / 2) - 1), tmp);
    cv::magnitude(tmp[0], tmp[1], fft_mag);

    cv::Mat max_e, sum_e;
    cv::reduce(fft_mag, max_e, 1, cv::REDUCE_MAX);
    cv::reduce(fft_mag, sum_e, 1, cv::REDUCE_SUM);
    cv::divide(max_e, sum_e - max_e + 1e-3, weight);

    refine_mask(heatmap, weight);

    // release
    tmp->release();
}

void pulse::refine_mask(cv::Mat& heatmap, cv::Mat& weight)
{
    if (weight.empty())
    {
        return;
    }
    else
    {
        heatmap = cv::Mat::zeros(param.frame_size, CV_32FC1);
        cv::Mat accumap = cv::Mat::zeros(param.frame_size, CV_32FC1);
        for (int i = 0; i < bbox.size(); i++)
        {
            cv::add(heatmap(bbox.at(i)), cv::Scalar(weight.at<float>(i, 0)), heatmap(bbox.at(i)));
            cv::add(accumap(bbox.at(i)), cv::Scalar(1), accumap(bbox.at(i)));
        }
        cv::divide(heatmap, accumap + 1e-6, heatmap);

        cv::Mat iheatmap;
        cv::integral(heatmap, iheatmap, CV_32FC1);

        float* iheatmap_data = (float*)iheatmap.data;
        for (int i = 0; i < bbox.size(); i++)
        {
            int x1 = bbox.at(i).x; int x2 = bbox.at(i).x + bbox.at(i).width - 1;
            int y1 = bbox.at(i).y; int y2 = bbox.at(i).y + bbox.at(i).height - 1;

            weight.at<float>(i, 0) = iheatmap_data[(y2 + 1) * iheatmap.cols + (x2 + 1)] + iheatmap_data[(y1)*iheatmap.cols + (x1)]
                                     - iheatmap_data[(y2 + 1) * iheatmap.cols + (x1)] - iheatmap_data[(y1)*iheatmap.cols + (x2 + 1)];
        }

        /*
        cv::Mat mask_refine = cv::Mat::zeros(mask.size(), CV_32FC1);
        for (int i = 0; i < this->bbox.size(); i++)
        {
            mask_refine.at<float>(i, 0) = (float) cv::mean(heatmap(bbox.at(i))).val[0];
        }
        */
        accumap.release();
        iheatmap.release();
    }
}

void pulse::calc_heartrate(const cv::Mat pulse, int& heartrate, float& quality)
{
    if (pulse.empty())
    {
        heartrate = 0;
        quality = 0;
        return;
    }

    // zero mean
    cv::Mat pulse_n;
    cv::subtract(pulse, cv::mean(pulse), pulse_n);

    // hanning windowing
    //hann = create_hann(pulse_n.cols);
    //cv::multiply(pulse_n, hann, pulse_hann);
    //pulse_hann = pulse_n.clone();

    // zero padding
    cv::Mat pulse_zp;
    cv::hconcat(pulse_n, cv::Mat::zeros(pulse_n.rows, param.fps * 60 - pulse_n.cols, CV_32FC1), pulse_zp);

    /*cv::Mat temp;
    cv::hconcat(pulse_n, cv::Mat::zeros(pulse_n.rows, param.fps * 60 - pulse_n.cols, CV_32FC1), temp);
    pulse_zp = temp;*/


    // spectrum
    cv::Mat spec = gen_spectrum(pulse_zp);

    // pulse rate
    int rate = -1; double maxval = 0;
    cv::minMaxIdx(spec.t(), 0, &maxval, 0, &rate);
    heartrate = rate;

    // pulse quality
    quality = (float)maxval / (cv::sum(spec).val[0] - maxval);

    // check and update buffer
    int len = 5 * param.fps;

    //if (heartrate >= 40 && heartrate <= 120)
    if (heartrate >= 40 && heartrate <= 180)
    {
        update_rate_trace(cv::Mat(1, 1, CV_32FC1, (float)heartrate), heartrate_trace, len); // 3 sec
    }

    double min_hr = -1, max_hr = -1;
    cv::minMaxIdx(heartrate_trace, &min_hr, &max_hr);

    // calculate average heart rate
    int range = 20;
    if(heartrate_trace.empty()){
        heartrate = 0;
    }
    else{
        heartrate = (int)(max_hr - min_hr) < range ? (int)cv::mean(heartrate_trace)[0] : 0;
    }

}

void pulse::update_rate_trace(const cv::Mat val, cv::Mat& trace, int len)
{
    if (val.empty()) return;

    if (trace.empty())
    {
        val.copyTo(trace);
    }
    else
    {
        if (trace.cols < len)
        {
            cv::hconcat(trace, val.col(val.cols - 1), trace);
        }
        else
        {
            cv::hconcat(trace.colRange(1, trace.cols), val.col(val.cols - 1), trace);
        }

        /*cv::Mat temp;
        if (trace.cols < len)
        {
            cv::hconcat(trace, val.col(val.cols - 1), temp);
        }
        else
        {
            cv::hconcat(trace.colRange(1, trace.cols), val.col(val.cols - 1), temp);
        }
        trace = temp;*/

    }
}

cv::Mat pulse::gen_spectrum(const cv::Mat trace)
{
    cv::Mat fft;
    cv::Mat tmp[2] = { trace, cv::Mat::zeros(trace.size(), trace.type()) };
    cv::merge(tmp, 2, fft);

    mxu::Mat mxu_fft(fft);
    mxu::_InputArray in_fft(mxu_fft);
    mxu::Mat output_fft;  // 创建输出矩阵
    mxu::_OutputArray out_fft(output_fft);
    mxu::dft(in_fft,out_fft,mxu::DFT_SCALE+mxu::DFT_COMPLEX_OUTPUT+mxu::DFT_ROWS);
    mxu::Mat o_fft = out_fft.getMat();
    fft = o_fft.toCvMat();
    //cv::dft(fft, fft, cv::DFT_SCALE + cv::DFT_COMPLEX_OUTPUT + cv::DFT_ROWS);
    cv::Mat fft_mag;
    cv::split(fft.colRange(0, floor(fft.cols / 2) - 1), tmp);
    cv::magnitude(tmp[0], tmp[1], fft_mag);

    // release
    tmp->release();

    return fft_mag;
}

void pulse::bandpass(cv::Mat& trace, const float band[2])
{
    cv::Mat fft;
    cv::Mat tmp[2] = { trace, cv::Mat::zeros(trace.size(), trace.type()) };
    cv::merge(tmp, 2, fft);

    mxu::Mat mxu_fft(fft);
    mxu::_InputArray in_fft(mxu_fft);
    mxu::Mat output_fft;  // 创建输出矩阵
    mxu::_OutputArray out_fft(output_fft);
    mxu::dft(in_fft,out_fft,mxu::DFT_SCALE+mxu::DFT_COMPLEX_OUTPUT+mxu::DFT_ROWS);
    mxu::Mat o_fft = out_fft.getMat();
    fft = o_fft.toCvMat();
      //cv::dft(fft, fft, cv::DFT_SCALE + cv::DFT_COMPLEX_OUTPUT + cv::DFT_ROWS);


    cv::Mat fft_band = cv::Mat::zeros(fft.size(), CV_32FC2);
    fft.colRange(band[0], band[1]).copyTo(fft_band.colRange(band[0], band[1]));

    mxu::Mat mxu_band(fft_band);
    mxu::_InputArray in_mxu_band(mxu_band);
    mxu::Mat output_trace;
    mxu::_OutputArray out_trace(output_trace);
    mxu::dft(in_mxu_band, out_trace, mxu::DFT_SCALE + mxu::DFT_REAL_OUTPUT + mxu::DFT_ROWS + mxu::DFT_INVERSE);
    output_trace = out_trace.getMat();
    trace = output_trace.toCvMat();
    //cv::dft(fft_band, trace, cv::DFT_SCALE + cv::DFT_REAL_OUTPUT + cv::DFT_ROWS + cv::DFT_INVERSE);

    // release
    tmp->release();
}


