
#include "socketClient.h"
 
SocketMatTransmissionClient::SocketMatTransmissionClient(void)
{
}
 
 
SocketMatTransmissionClient::~SocketMatTransmissionClient(void)
{
}
 
 
int SocketMatTransmissionClient::socketConnect(const char* IP, int PORT)
{
	struct sockaddr_in    servaddr;
 
	if ((sockClient = socket(AF_INET, SOCK_STREAM, 0)) < 0) 
	{
		printf("create socket error: %s(errno: %d)\n", strerror(errno), errno);
		return -1;
	}
 
	memset(&servaddr, 0, sizeof(servaddr));
	servaddr.sin_family = AF_INET;
	servaddr.sin_port = htons(PORT);
	if (inet_pton(AF_INET, IP, &servaddr.sin_addr) <= 0) 
	{
		printf("inet_pton error for %s\n", IP);
		return -1;
	}
 
	if (connect(sockClient, (struct sockaddr*)&servaddr, sizeof(servaddr)) < 0) 
	{
		printf("connect error: %s(errno: %d)\n", strerror(errno), errno);
		return -1;
	}
	else 
	{
		printf("connect successful!\n");
		return 1;
	}
}
 
 
void SocketMatTransmissionClient::socketDisconnect(void)
{
	close(sockClient);
	printf("socketDisconnect successful!\n");

}
 
int SocketMatTransmissionClient::transmitImg(cv::Mat& image)
{
	// 以前传的sigmastar是黑白图，单通道
	// 现在是三通道彩色图
	// 因此需要length*3
	int LENGTH_ = image.size().height * image.size().width * 3;
	if (send(sockClient, image.data, LENGTH_, MSG_NOSIGNAL) < 0) 
	{
		printf("send msg error: %s(errno :%d)\n", strerror(errno), errno);
		return -1;
	}
    return 1;
}

int SocketMatTransmissionClient::transmitYUV(cv::Mat& image)
{
	int LENGTH_ = image.size().height * image.size().width;
	if (send(sockClient, image.data, LENGTH_, MSG_NOSIGNAL) < 0) 
	{
		printf("send msg error: %s(errno :%d)\n", strerror(errno), errno);
		return -1;
	}
    return 1;
}

int SocketMatTransmissionClient::transmitRGB(cv::Mat& image)
{
	int LENGTH_ = image.size().height * image.size().width * 3;
	printf("img size height:%d , img size width:%d\n", image.size().height, image.size().width);

	if (send(sockClient, image.data, LENGTH_, MSG_NOSIGNAL) < 0) 
	{
		printf("send msg error: %s(errno :%d)\n", strerror(errno), errno);
		return -1;
	}
    return 1;
}

int SocketMatTransmissionClient::transmitImg_signal(cv::Mat& image, cv::Mat& breath_img, int  BR, float QM)
{
	int LENGTH_ = image.size().height * image.size().width;
	int LENGTH_breath = breath_img.size().height * breath_img.size().width * 4;
	memcpy(&data.image_, image.data, LENGTH_);
	memcpy(&data.signal_, breath_img.data, LENGTH_breath);
	data.BR_ = BR;
	data.QM_ = QM;

	if (send(sockClient,(unsigned char*)&data, sizeof(data), MSG_NOSIGNAL) < 0) 
	{
		printf("send msg error: %s(errno :%d)\n", strerror(errno), errno);
		return -1;
	}
    return 1;
}

int SocketMatTransmissionClient::transmitImg_value(cv::Mat& image, cv::Mat& breath_img, int  BR, float QM)
{
	int LENGTH_ = image.size().height * image.size().width;
    dataV.signal_ = breath_img.at<float>(0, breath_img.cols - 1);
	memcpy(&dataV.image_, image.data, LENGTH_);

	dataV.BR_ = BR;
	dataV.QM_ = QM;

	if (send(sockClient,(unsigned char*)&dataV, sizeof(dataV), MSG_NOSIGNAL) < 0) 
	{
		printf("send msg error: %s(errno :%d)\n", strerror(errno), errno);
		return -1;
	}
    return 1;
}

int SocketMatTransmissionClient::transmitImg_value_test(cv::Mat& image, cv::Mat& breath_img, int  BR, float QM, float AC, long sec, long usec)
{
	int LENGTH_ = image.size().height * image.size().width;
    dataVT.signal_ = breath_img.at<float>(0, breath_img.cols - 1);
	memcpy(&dataVT.image_, image.data, LENGTH_);

	dataVT.BR_ = BR;
	dataVT.QM_ = QM;
	dataVT.AC_ = AC;
	dataVT.sec_ = sec;
	dataVT.usec_ = usec;

	if (send(sockClient,(unsigned char*)&dataVT, sizeof(dataVT), MSG_NOSIGNAL) < 0) 
	{
		printf("send msg error: %s(errno :%d)\n", strerror(errno), errno);
		return -1;
	}
    return 1;
}

int SocketMatTransmissionClient::transmitImg_img_test(cv::Mat& image)
{
	int LENGTH_ = image.size().height * image.size().width;
    dataVT.signal_ = 0;
	memcpy(&dataVT.image_, image.data, LENGTH_);
	dataVT.BR_ = 0;
	dataVT.QM_ = 0;
	dataVT.AC_ = 0;
	dataVT.sec_ = 0;
	dataVT.usec_ = 0;

	if (send(sockClient,(unsigned char*)&dataVT, sizeof(dataVT), MSG_NOSIGNAL) < 0) 
	{
		printf("send msg error: %s(errno :%d)\n", strerror(errno), errno);
		return -1;
	}
    return 1;
}