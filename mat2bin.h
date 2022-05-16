#pragma once
#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>

class mat2bin
{
public:
	mat2bin(const std::string path);
	void save_mat(cv::Mat& mat);
	void close();

private:
	std::ofstream fs;
	bool init_header = false;
	int channels;
	int depth;
};
