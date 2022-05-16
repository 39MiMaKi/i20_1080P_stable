#pragma once
#include <opencv2/opencv.hpp>

class debayer
{
public:
	debayer();
	cv::Mat convert(const cv::Mat mat);
	cv::Mat convert_yuv(const cv::Mat mat);
};
