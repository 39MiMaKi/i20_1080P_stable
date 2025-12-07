//
// Created by rfv56 on 2024/8/14.
//

#ifndef __UTILS_H
#define __UTILS_H

#include <opencv2/opencv.hpp>
#include <fstream>
#include <atomic>
#include <iostream>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <cstdint>
#include "imp/imp_isp.h"
#include "AlgoOverrideCfgData.h"

cv::Point2f rotatePoint(const cv::Point2f &point, int angle, const cv::Size &imageSize);

cv::Rect UnpadRect(const cv::Rect &rect, const cv::Size &imageSize, const cv::Size &paddingSize);

cv::Rect rotateFaceBox(const cv::Rect &faceBox, int angle, const cv::Size &imageSize, const cv::Size &paddingSize);

cv::Rect calculateChestBox(const cv::Rect &faceBox, int angle, const cv::Size &imageSize, const cv::Size &paddingSize);
cv::Rect calculateChestBox_2(const cv::Rect &faceBox);
cv::Rect calculateChestBox(const cv::Rect &face_rect);
void softmax(cv::Point2f *point);

int openHCG(bool open);
int readHCG();

int Auto_brightness_control(cv::Mat gray);
float Auto_IspD_gain_control(cv::Mat gray);

void set_Auto_EXP();

void set_EXP(int exp, int currentBrightness);

cv::Rect adjust_rect(const cv::Rect &currentRect, const cv::Rect &detectedFaceRect, const cv::Size &boundarySize);

float calculateWeightedStd(const std::unordered_map<int, int> &peak_counts);

unsigned int pack_version(unsigned char major, unsigned char minor, unsigned char patch, unsigned char build);

cv::Rect mapFaceRectToResized(const cv::Rect& face_rect, const cv::Rect& chest_rect, const cv::Size& target_size);

// 将归一化ROI坐标转换为像素坐标
cv::Rect convertNormalizedRoiToPixel(const IBABY_Rect& normalized_roi, const cv::Size& image_size);

#endif //__UTILS_H
