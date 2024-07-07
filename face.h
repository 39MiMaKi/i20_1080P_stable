#include <opencv2/opencv.hpp>
#include <vector>
#include <iostream>
#include <cmath>
#include <algorithm>

struct face_info
{
    cv::Rect faceroi;
    cv::Point2i lefteye;
    cv::Point2i righteye;
    float score = 0;
};

class face
{
private:
    const std::vector<std::vector<float>> min_sizes = {
        {10.0f,  16.0f,  24.0f},
        {32.0f,  48.0f},
        {64.0f,  96.0f},
        {128.0f, 192.0f, 256.0f}
    };
    const std::vector<int> steps = { 8, 16, 32, 64 };
    const std::vector<float> variance = { 0.1, 0.2 };

    int in_w;
    int in_h;
    int out_w;
    int out_h;

    std::vector<cv::Size> feature_map_sizes;
    std::vector<cv::Rect2f> priors;
    cv::Size facedetect_sz;
    cv::dnn::Net net;

private:
    std::vector<cv::Rect2f> generate_priors();

public:
    face(cv::Size frame_size, std::string path);
    ~face();
    void init(const cv::Size input_shape, const cv::Size output_shape);
    face_info decode(const cv::Mat& loc, const cv::Mat& conf, const cv::Mat& iou, const float ignore_score = 0.3);
    face_info decode(const cv::Mat loc, const cv::Mat conf, const float ignore_score = 0.3);
    face_info detect(const cv::Mat rgb);

};