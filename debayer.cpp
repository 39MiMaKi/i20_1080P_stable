#include "debayer.h"

debayer::debayer()
{
}

cv::Mat debayer::convert(const cv::Mat mat)
{
	cv::Size dsz = cv::Size(mat.cols / 2, mat.rows / 2);

	cv::Mat mat_ext;
	cv::hconcat(mat, mat.col(mat.cols - 1), mat_ext);
	cv::vconcat(mat_ext, mat_ext.row(mat_ext.rows - 1), mat_ext);

	cv::Mat R, G1, G2, B;
	cv::resize(mat_ext.colRange(0, mat_ext.cols - 1), R, dsz, 0, 0, cv::INTER_NEAREST);
	cv::resize(mat_ext.colRange(1, mat_ext.cols), G1, dsz, 0, 0, cv::INTER_NEAREST);
	cv::resize(mat_ext.rowRange(1, mat_ext.rows), G2, dsz, 0, 0, cv::INTER_NEAREST);
	cv::resize(mat_ext.rowRange(1, mat_ext.rows).colRange(1, mat_ext.cols), B, dsz, 0, 0, cv::INTER_NEAREST);

	cv::Mat G = (G1 + G2) / 2;

	cv::Mat bgr;
	cv::merge(std::vector<cv::Mat>{B, G, R}, bgr);

	return bgr;
}

cv::Mat debayer::convert_yuv(const cv::Mat mat)
{
	int h = mat.rows / 1.5;
	
	cv::Mat y;
	mat.rowRange(0, h).copyTo(y);
	cv::resize(y, y, cv::Size(), 0.5, 0.5, cv::INTER_NEAREST);

	cv::Mat uv;
	mat.rowRange(h, mat.rows).copyTo(uv);

	cv::Mat u, v;
	cv::resize(uv.colRange(0, uv.cols - 1), u, cv::Size(), 0.5, 1, cv::INTER_NEAREST);
	cv::resize(uv.colRange(1, uv.cols),     v, cv::Size(), 0.5, 1, cv::INTER_NEAREST);

	cv::Mat yuv;
	cv::merge(std::vector<cv::Mat>{y, u, v}, yuv);

	return yuv;
}
