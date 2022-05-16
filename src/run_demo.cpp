#include "opencv2/opencv.hpp"
#include "recorder.h"
#include <fstream>
#include <iostream>

int main(int argc, char* argv[])
{
	// define parameters
	std::string video_dir = "xxxxxx\\test recording";
	std::string video_name = "Test1";
	int frame_num = 100;

	// open camera
	

	/*cv::VideoCapture cap(0);
	if (!cap.isOpened()) { //This section prompt an error message if no video stream is found//
		std::cout << "No video stream detected" << std::endl;
		return-1;
	}*/

	// parallelizaiton
	recorder rec(video_dir, video_name);
	std::thread T(&recorder::save_image_rgb_1cam, &rec);

	// reading
	double t1 = (double)cv::getTickCount();

	for (int frame_idx = 0; frame_idx < frame_num; frame_idx++)
	{
		double t2 = (double)cv::getTickCount();
		double t_diff = (t2 - t1) / cv::getTickFrequency();
		double fps = frame_idx / t_diff;
		std::cout << "frame_idx = " << frame_idx << ", fps = " << fps << std::endl;

		// read video frame
		cv::Mat im;
		// cap >> im;
		
		// store RGB frame into buffer
		if (rec.save_flag == true)
		{
			rec.mtx_rgb.lock();
			rec.set_image_rgb_1cam(im);
			rec.mtx_rgb.unlock();
		}

		// display
		//char key = cv::waitKey(1);
		//cv::imshow("camera0", im);
	}

	//cap.release();
	
	T.detach();


	return 0;
}
