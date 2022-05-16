#include "recorder.h"
#include <iostream> 
#include <numeric>
// #include <windows.h>
#include <unistd.h>
#include "mat2bin.h"

#include <thread>         // std::thread, std::thread::id, std::this_thread::get_id
#include <chrono>         // std::chrono::seconds

recorder::recorder(const std::string video_dir, std::string video_name)
{
	save_path = video_dir + "/" + video_name;
	// save_path = "/tmp/tf/test1.bin";
	printf("save_path:%s\n", save_path.c_str());
	//bool flag = CreateDirectoryW(std::wstring(save_path.begin(), save_path.end()).c_str(), NULL);
	//save_path = save_path + "\\" + video_name + ".bin";
}

/*
recorder::recorder(const std::string video_dir, std::string trial_name, std::string video_name)
{
	save_path = video_dir + "\\" + trial_name;
	bool flag = CreateDirectoryW(std::wstring(save_path.begin(), save_path.end()).c_str(), NULL);
	save_path = save_path + "\\" + video_name;
}
*/

void recorder::save_image_rgb_1cam()
{
	// specify saving path
	// mat2bin m2b(save_path);
	mat2bin m2b(save_path + ".bin"); //video_cam1
	// mat2bin m2b(save_path); //video_cam1

	while (save_flag)
	{
		// printf("save_path:%s\n", save_path.c_str());

		// check
		if (imbuf_rgb_1.empty())
		{
			// std::this_thread::sleep_for(std::chrono::milliseconds(10));
			usleep(1000);
		}
		else
		{
			// read data from buffer
			mtx_rgb.lock();
			cv::Mat im = imbuf_rgb_1.at(0).clone(); imbuf_rgb_1.pop_front();
			mtx_rgb.unlock();

			m2b.save_mat(im);
		}
		//std::cout << im_buf_rgb.size() << " " << std::endl;
	}

	// save remaining frames in buffer
	while (imbuf_rgb_1.size() > 0)
	{
		cv::Mat im = imbuf_rgb_1.at(0).clone(); imbuf_rgb_1.pop_front();
		m2b.save_mat(im);
		//std::cout << "Buffer size = " << imbuf_rgb_1.size() << std::endl;
	}

	m2b.close();

	// close writer and clean buffer
	imbuf_rgb_1.clear();

	stop_flag = true;
}


void recorder::save_image_rgb_2cam()
{
	mat2bin m2b_1(save_path + "video_cam1.bin");
	mat2bin m2b_2(save_path + "video_cam2.bin");

	while (save_flag)
	{
		// check
		if (imbuf_rgb_1.empty() || imbuf_rgb_2.empty()) continue;

		// read data from buffer
		mtx_rgb.lock();
		cv::Mat im1 = imbuf_rgb_1.at(0).clone(); imbuf_rgb_1.pop_front();
		cv::Mat im2 = imbuf_rgb_2.at(0).clone(); imbuf_rgb_2.pop_front();
		mtx_rgb.unlock();

		m2b_1.save_mat(im1);
		m2b_2.save_mat(im2);
		//std::cout << im_buf_rgb_1.size() << " " << im_buf_rgb_2.size() << std::endl;
	}

	while (imbuf_rgb_1.size() > 0)
	{
		cv::Mat im1 = imbuf_rgb_1.at(0).clone(); imbuf_rgb_1.pop_front();
		m2b_1.save_mat(im1);
	}

	while (imbuf_rgb_2.size() > 0)
	{
		cv::Mat im2 = imbuf_rgb_2.at(0).clone(); imbuf_rgb_2.pop_front();
		m2b_2.save_mat(im2);
	}

	// close writer and clean buffer
	imbuf_rgb_1.clear();
	imbuf_rgb_2.clear();

	stop_flag = true;
}



void recorder::save_image_rgb_3cam()
{
	mat2bin m2b_1(save_path + "_cam1.bin");
	mat2bin m2b_2(save_path + "_cam2.bin");
	mat2bin m2b_3(save_path + "_cam3.bin");

	while (save_flag)
	{
		// check
		if (imbuf_rgb_1.empty() || imbuf_rgb_2.empty() || imbuf_rgb_3.empty()) continue;

		// read data from buffer
		mtx_rgb.lock();
		cv::Mat im1 = imbuf_rgb_1.at(0).clone(); imbuf_rgb_1.pop_front();
		cv::Mat im2 = imbuf_rgb_2.at(0).clone(); imbuf_rgb_2.pop_front();
		cv::Mat im3 = imbuf_rgb_3.at(0).clone(); imbuf_rgb_3.pop_front();
		mtx_rgb.unlock();

		m2b_1.save_mat(im1);
		m2b_2.save_mat(im2);
		m2b_3.save_mat(im3);
		
		//std::cout << imbuf_rgb_1.size() << " " << imbuf_rgb_2.size() << " " << imbuf_rgb_3.size() << std::endl;
	}

	while (imbuf_rgb_1.size() > 0)
	{
		cv::Mat im1 = imbuf_rgb_1.at(0).clone(); imbuf_rgb_1.pop_front();
		m2b_1.save_mat(im1);
	}

	while (imbuf_rgb_2.size() > 0)
	{
		cv::Mat im2 = imbuf_rgb_2.at(0).clone(); imbuf_rgb_2.pop_front();
		m2b_2.save_mat(im2);
	}

	while (imbuf_rgb_3.size() > 0)
	{
		cv::Mat im3 = imbuf_rgb_3.at(0).clone(); imbuf_rgb_3.pop_front();
		m2b_3.save_mat(im3);
	}

	// close writer and clean buffer
	imbuf_rgb_1.clear();
	imbuf_rgb_2.clear();
	imbuf_rgb_3.clear();

	stop_flag = true;
}


void recorder::set_image_rgb_1cam(const cv::Mat im1)
{
	imbuf_rgb_1.push_back(im1.clone());
}


void recorder::set_image_rgb_2cam(const cv::Mat im1, const cv::Mat im2)
{
	imbuf_rgb_1.push_back(im1);
	imbuf_rgb_2.push_back(im2);
}

void recorder::set_image_rgb_3cam(const cv::Mat im1, const cv::Mat im2, const cv::Mat im3)
{
	imbuf_rgb_1.push_back(im1);
	imbuf_rgb_2.push_back(im2);
	imbuf_rgb_3.push_back(im3);
}
