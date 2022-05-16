#pragma once
#include "opencv2/opencv.hpp"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <unistd.h>
#include <sys/types.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>

#include "constHead.h"

//const int trace_len = FPS * 6 - 1; // 6 sec * 10 fps
const int trace_len = FPS * 6; // 6 sec * 10 fps

// 定义结构体传出img+siganl
typedef struct dataIm_
{
	unsigned char image_[IMG_WIDTH * IMG_HEIGHT];
	unsigned char signal_[trace_len * 1* 4]; //
	int BR_; //呼吸率
	float QM_; //质量
} dataIm;

// 定义结构体传出img+value
typedef struct dataIm_v
{
	unsigned char image_[IMG_WIDTH * IMG_HEIGHT];
	float signal_; //
	int BR_; //呼吸率
	float QM_; //质量
} dataImValue;

typedef struct dataIm_vT
{
	unsigned char image_[IMG_WIDTH * IMG_HEIGHT];
	float signal_; //
	int BR_; //呼吸率
	float QM_; //质量
	float AC_; //活跃度
	// unsigned long long TM_; //时间戳
	long sec_; //时间戳
	long usec_; //时间戳


} dataImValueTest;

class SocketMatTransmissionClient
{
public:
	SocketMatTransmissionClient(void);
	~SocketMatTransmissionClient(void);
 
private:
	int sockClient;
	dataIm data;
    dataImValue dataV;
	dataImValueTest dataVT;
public:

 
	// 打开socket连接
	// params :	IP		服务器的ip地址
	//			PORT	传输端口
	// return : -1		连接失败
	//			1		连接成功
	int socketConnect(const char* IP, int PORT);
 
 
	// 传输图像
	// params : image 待传输图像
	// return : -1		传输失败
	//			1		传输成功
	int transmitImg(cv::Mat& image);
	int transmitYUV(cv::Mat& image);
	int transmitRGB(cv::Mat& image);

	int transmitImg_signal(cv::Mat& image, cv::Mat& breath_img, int  BR, float QM);

	int transmitImg_value(cv::Mat& image, cv::Mat& breath_img, int  BR, float QM);

	//传输数据到PC 测试阶段
	int transmitImg_value_test(cv::Mat& image, cv::Mat& breath_img, int  BR, float QM, float AC, long sec, long usec);
 
	int transmitImg_img_test(cv::Mat& image);
 
	// 断开socket连接
	void socketDisconnect(void);
};
