#include <opencv2/opencv.hpp>
#include <mutex>
#include <iostream> 

class recorder
{
public:
	// recorder(const std::string video_dir, std::string trial_name, std::string video_name);
	recorder(const std::string video_dir, std::string video_name);

	void set_image_rgb_1cam(const cv::Mat im1);
	void set_image_rgb_2cam(const cv::Mat im1, const cv::Mat im2);
	void set_image_rgb_3cam(const cv::Mat im1, const cv::Mat im2, const cv::Mat im3);

	void save_image_rgb_1cam();
	void save_image_rgb_2cam();
	void save_image_rgb_3cam();

	std::mutex mtx_rgb;

	bool save_flag = true;//true false
	bool stop_flag = false;

private:

	std::string save_path;

	std::deque<cv::Mat> imbuf_rgb_1;
	std::deque<cv::Mat> imbuf_rgb_2;
	std::deque<cv::Mat> imbuf_rgb_3;

};
