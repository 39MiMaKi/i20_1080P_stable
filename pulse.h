#pragma once
#include <opencv2/opencv.hpp>
#include <iostream>
#include <numeric>
#include "include/core/mxu_core.hpp"
#include "include/imgproc/mxu_imgproc.hpp"

struct pulse_info
{
    std::vector<float> ppg_signal;
    float	 ppg_qual = 0;
    int		 heartrate = 0;
    std::vector<cv::Rect> bbox_select;
    float    live_status = 0;

};

struct pulse_param
{
    /*std::vector<int> bbox_size = std::vector<int>{ 10, 20, 40, 80, 120 };
    std::vector<float> bbox_step = std::vector<float>{ 1, 1, 1, 0.5, 0.5 };*/

    std::vector<int> bbox_size = std::vector<int>{ 10, 20, 48 };
    std::vector<float> bbox_step = std::vector<float>{1, 0.5, 0.25 };

    float data[3] = { 0.5, 0.8, 0.3 };
    //float data[3] = { 1,1,1 };
    cv::Mat pbv = cv::Mat(1, 3, CV_32FC1, data);

    //float bandpassfilt[2] = { 3, 10 }; //{ 3, 8 };
    //float bandpassfilt[2] = { 10, 40 }; //win=10s
    //float bandpassfilt[2] = { 5, 20 }; //win=10s

//    float bandpassfilt[2] = { 3, 12 }; //win=7s
    float bandpassfilt[2] = { 1, 15 }; //20 - 300
    //float bandpassfilt[2] = { 3, 12 }; //60 - 240  // i20
    float overlap_ratio_min = 0.8;
    float size_ratio_max = 2;
    float size_ratio_min = 0.1;

    int select_topK = 10;
    bool one_flag = true;
    int		 fps;
    cv::Size frame_size;
    int		 win_len;
    int      live_len;
    int		 rate_len;
    float snr_threshold;
    float ratio_threshold; // 新增的比例阈值
};
class pulse
{
public:
    //pulse(const cv::Size frame_size, const int fps);
    pulse(const cv::Size frame_size, const int fps);
    pulse_info	detect(const cv::Mat rgb, const cv::Rect faceroi, const bool night_flag);
    cv::Mat		plot_heatmap(const cv::Mat frame, const cv::Mat heatmap);
    cv::Mat		plot_signal(const cv::Mat im, const std::vector<float> ppg_signal);
    std::vector<cv::Rect> bbox, bbox_select, bbox_topK_bgr, bbox_topK_g;

    pulse_param param;
    cv::Mat		heatmap;
    cv::Mat		PPG_bgr, PPG_g;
    float      smoothed_ratio;
private:
    std::vector<float> ratio_trace;
    void		gen_bbox(const int frame_width, const int frame_height, std::vector<cv::Rect>& bbox);
    cv::Mat		gen_color_triplet(const cv::Mat rgb, const std::vector<cv::Rect> bbox);
    void		concatenate(const cv::Mat val, cv::Mat& trace, int len);
    cv::Vec3f	get_bbox_sum(const cv::Mat mat, int x1, int y1, int x2, int y2);

    void		preprocess(cv::Mat& rgb_trace);
    void		gen_heatmap_weight(const cv::Mat trace, cv::Mat& heatmap, cv::Mat& weight);
    void		refine_mask(cv::Mat& heatmap, cv::Mat& weight);
    void		calc_heartrate(const cv::Mat pulse, int& heartrate, float& quality);

    //cv::Mat		extract_ppg(cv::Mat& rgb_trace, const bool night_flag);
    cv::Mat   extract_ppg(cv::Mat& rgb_trace, const bool night_flag);
    cv::Mat		gen_snr(const cv::Mat trace);

    void		overlap_add(const std::vector<float> val, std::vector<float>& buf, int len);
    void		overlap_add(const cv::Mat val, cv::Mat& buf, int len);

    void	detrend(cv::Mat& trace, const cv::Mat A);
    void	fitcurve(cv::Mat& x, const cv::Mat B, const int framelen);
    cv::Mat createA(const int N, const float lambda);
    cv::Mat createB(const int framelen, const int order);
    cv::Mat createC(const int framelen, const float lambda_low, const float lambda_hig);
    cv::Mat refine_mask(const cv::Mat mask);

    void	gen_weight(const cv::Mat ac, cv::Mat& weight);
    cv::Mat gen_spectrum(const cv::Mat trace);
    cv::Mat create_hann(int size);

    void	bandpass(cv::Mat& trace, const float band[2]);
    void	update_rate_trace(const cv::Mat val, cv::Mat& trace, int len);

    cv::Mat	hann, hann_mat;
    cv::Mat	detrend_mat;
    cv::Mat	rgb_trace;
    cv::Mat heartrate_trace;
    cv::Mat temp_rgb_trace;
    cv::Mat temp_buf;
};