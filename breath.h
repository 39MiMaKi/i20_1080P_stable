#pragma once
#include <opencv2/opencv.hpp>
#include <iostream>
#include <numeric>

typedef struct breath_info
{
	cv::Mat  breath;
	float	 quality;
	float	 activity;

	std::vector<float> breath_signal;
	std::vector<float> activity_signal;
	std::vector<float> quality_signal;

	int		 breathrate;
	cv::Rect face_roi;
	cv::Rect chest_roi;
};

class breath
{
public:
	breath(const cv::Size frame_size, const int fps);
	breath_info	gen_breath(const cv::Mat frame, const cv::Rect roi);
	cv::Mat plot_heatmap(const cv::Mat frame, const cv::Rect roi);
	cv::Mat plot_signal(const cv::Mat im, const std::vector<float> breath_signal, const std::vector<float> quality_signal);

private:
	/*****************************************************************************************
	************** functions *****************************************************************
	*****************************************************************************************/
	void	gen_bbox(const int frame_width, const int frame_height, std::vector<cv::Rect>& bbox);
	void	update_frame_buffer(cv::Mat frame, cv::Mat& frame_pre, cv::Mat& frame_cur);
	void	gen_y_shifts(const cv::Mat frame_pre, const cv::Mat frame_cur, cv::Mat& localshift);
	void	gen_xy_shifts(const cv::Mat frame_pre, const cv::Mat frame_cur, const cv::Rect roi, cv::Mat& localshift_ang);
	//void	gen_local_traces(const cv::Mat localshift, cv::Mat& localtrace, cv::Mat& localtrace_resp, cv::Mat& localtrace_acti);
	void	gen_local_traces(const cv::Mat localshift_ang, cv::Mat& localtrace_resp, cv::Mat& localtrace_acti);
	// void	gen_global_breath(const cv::Mat trace, cv::Mat& breath);
	void    gen_global_breath(const cv::Mat trace, cv::Mat& breath);

	void	detrend(cv::Mat& trace, const cv::Mat A);
	void	fitcurve(cv::Mat& x, const cv::Mat B, const int framelen);
	cv::Mat createA(const int N, const float lambda);
	cv::Mat createB(const int framelen, const int order);
	cv::Mat createC(const int framelen, const float lambda_low, const float lambda_hig);
	cv::Mat refine_mask(const cv::Mat mask);

	void	gen_weight(const cv::Mat ac, cv::Mat& weight);
	cv::Mat gen_spectrum(const cv::Mat trace);
	cv::Mat create_hann(int size);
	void	calc_breathrate(const cv::Mat breath, const float activity, int& breathrate, float& quality);
	void    calc_activity(const cv::Mat traces, float& activity);
	void    update_buf(const cv::Mat val, cv::Mat& buf, int len, bool cumsum_flag);
	void	modify_breathshape(cv::Mat& trace);

	void concatenate(const cv::Mat trace, std::vector<float>& breath_signal, const int len);
	void concatenate(const float activity, std::vector<float>& activity_signal, const int len);
	void gen_accumap();

	/*****************************************************************************************
	************** global variables ***********************************************************
	*****************************************************************************************/
	int		 fps;
	cv::Size frame_size;
	/***************************************************************/
	std::vector<cv::Rect> bbox;
	std::vector<int>	  bbox_size;
	std::vector<double>	  bbox_step;
	/***************************************************************/
	cv::Mat gray;
	cv::Mat grayf;
	cv::Mat frame_pre;
	cv::Mat frame_cur;
	/***************************************************************/
	cv::Mat frame_sub, frame_add;
	cv::Mat kernel_dx, kernel_dy, kernel_dt;
	cv::Mat shift_x, shift_y, shift_t;
	cv::Mat dx, dy, dt;
	cv::Mat dydy, dydt, dxdx, dxdt, dxdy;
	cv::Mat idydy, idydt, idxdx, idxdt, idxdy;
	cv::Mat localshift_ang, localshift_mag, localshift_ang_n;
	cv::Mat localdt, idt;
	cv::Mat hann_im;
	/***************************************************************/
	cv::Mat localtrace_ang, localtrace_ang_d;
	cv::Mat localtrace_resp;
	cv::Mat localtrace_acti;
	int		motion_len;
	int		localtrace_resp_len;
	int     localtrace_acti_len;
	/***************************************************************/
	cv::Mat globaltrace_resprate;
	cv::Mat globaltrace_activity;
	cv::Mat globaltrace_quality;
	int		globaltrace_resprate_len;
	int		globaltrace_activity_len;
	/***************************************************************/
	cv::Mat trace_n;
	cv::Mat trace_ac;
	cv::Mat weight;
	cv::Mat heatmap;
	cv::Mat softmask;
	cv::Mat softmask_acc;
	cv::Mat quals;
	cv::Mat quals_sort;
	cv::Mat breath_ref;
	float	mask_qual;
	/***************************************************************/
	cv::Mat breath_n;
	cv::Mat	hann;
	cv::Mat breath_hann;
	cv::Mat breath_zp;
	cv::Mat spec;
	float	breath_qual;
	/***************************************************************/
	cv::Mat fft;
	cv::Mat fft_mag;
	/***************************************************************/
	cv::Mat hanns;
	cv::Mat traces_n;
	cv::Mat traces_hanns;
	cv::Mat energy;
	cv::Mat energy_sort;
	/***************************************************************/
	cv::Mat cumsum;
	cv::Mat shape;
	cv::Mat	detrend_mat;

	cv::Mat accumap_global;
	// int		curvefit_len;
	// cv::Mat	curvefit_mat;
	// cv::Mat curvefit_beg;
	// cv::Mat curvefit_cen;
	// cv::Mat curvefit_end;
	/***************************************************************/
	int		breathrate_minmax_thr;
	float	activity_thr_low, activity_thr_hig;
	float	qual_thr;
	float	faceroi_thr;
	cv::Scalar avg, stddev;
	float   face_flag;
	float	face_present_thr;
};