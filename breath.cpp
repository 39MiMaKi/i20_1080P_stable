#include "breath.h"

breath::breath(const cv::Size frame_size, const int fps)
{
	this->fps = fps;
	this->frame_size = frame_size;

	//this->bbox_size = std::vector<int>{ 30, 60, 90 }; // {30, 40, 60}
	//this->bbox_size = std::vector<int>{ 10, 20, 40, 80 }; // {30, 40, 60}
	//this->bbox_size = std::vector<int>{ 15, 80, 100}; // {30, 40, 60}
	//this->bbox_step = std::vector<double>{ 1, 0.5, 0.25 }; // {1, 0.5, 0.25}
	//this->bbox_step = std::vector<double>{ 1, 0.5, 0.5}; // {1, 0.5, 0.25}
	this->bbox_size = std::vector<int>{ 10, 20, 40, 80 }; // {30, 40, 60}
	this->bbox_step = std::vector<double>{ 1, 1, 1, 0.5 }; // {1, 0.5, 0.25}
	gen_bbox(frame_size.width, frame_size.height, bbox);
	cv::createHanningWindow(hann_im, frame_size, CV_32FC1);
	// std::cout << bbox.size() << std::endl;

	gen_accumap();

	float data[3] = { 0.5, 0, -0.5 };
	this->kernel_dy = cv::Mat(3, 1, CV_32FC1, data);
	this->kernel_dx = cv::Mat(1, 3, CV_32FC1, data);

	this->kernel_dy = cv::Mat(3, 1, CV_32FC1);
	this->kernel_dy.at<float>(0, 0) = 0.5;
	this->kernel_dy.at<float>(1, 0) = 0.0;
	this->kernel_dy.at<float>(2, 0) = -0.5;

	this->kernel_dx = cv::Mat(1, 3, CV_32FC1);
	this->kernel_dx.at<float>(0, 0) = 0.5;
	this->kernel_dx.at<float>(0, 1) = 0.0;
	this->kernel_dx.at<float>(0, 2) = -0.5;


	this->motion_len = 3 * fps; // 3 sec length
	this->localtrace_resp_len = 15 * fps; // 10 sec length
	this->localtrace_acti_len = 10 * fps; // 10 sec length

	this->detrend_mat = createC(this->motion_len, 1, 100);
	this->hann = create_hann(localtrace_resp_len);

	this->globaltrace_resprate_len = fps * 5; // 3-sec buffer
	this->globaltrace_activity_len = fps * 1; // 3-sec buffer

	this->activity_thr_low = 0; // activity threshold low
	this->activity_thr_hig = 100; // activity threshold high
	this->breathrate_minmax_thr = 5; // 5 bpm contrast
	this->qual_thr = 5; // 5;
	this->faceroi_thr = 0.8;
	this->face_present_thr = fps * 60 * 2; // 2 min

}

/***************************************************************
**** generate breath informatics *******************************
***************************************************************/
breath_info breath::gen_breath(const cv::Mat gray, const cv::Rect roi)
{
	// update frame buffer
	update_frame_buffer(gray, frame_pre, frame_cur);

	// generate local shifts
	gen_xy_shifts(frame_pre, frame_cur, roi, localshift_ang);

	// generate local traces
	gen_local_traces(localshift_ang, localtrace_resp, localtrace_acti);

	breath_info bi;

	// generate breath signal
	gen_global_breath(localtrace_resp, bi.breath);
	/*if(!bi.breath.empty())
		std::cout << "breath = " << bi.breath.at<float>(0,0) << std::endl;*/
	// generate activity
	calc_activity(localtrace_acti, bi.activity);
	// generate breathing rate
	calc_breathrate(bi.breath, bi.activity, bi.breathrate, bi.quality);
	// modify breath signal shape
	modify_breathshape(bi.breath);
	
	concatenate(bi.breath, bi.breath_signal, 1 * 60 * fps); // generate breath signal
	concatenate(bi.activity, bi.activity_signal, 1 * 60 * fps); // generat activity signal
	concatenate(bi.quality, bi.quality_signal, 1 * 60 * fps); // generat activity signal

	return bi;
}

/***************************************************************
**** update frame pairs ****************************************
***************************************************************/
void breath::update_frame_buffer(const cv::Mat frame, cv::Mat& frame_pre, cv::Mat& frame_cur)
{
	if (frame.empty()) return;

	// check frame channel
	if (frame.channels() > 1)
	{
		cv::cvtColor(frame, gray, cv::COLOR_RGB2GRAY);

		// convert uint8 to float32, 255 to 1
		gray.convertTo(grayf, CV_32FC1, (float)1. / 255);
	}
	else
	{
		// convert uint8 to float32, 255 to 1
		frame.convertTo(grayf, CV_32FC1, (float)1. / 255);
	}

	// normalize local intensity
	// cv::divide(grayf, cv::mean(grayf), grayf);

	// update previous frame and current frame
	if (frame_pre.empty() && frame_cur.empty())
	{
		grayf.copyTo(frame_pre);
		grayf.copyTo(frame_cur);
	}
	else
	{
		frame_cur.copyTo(frame_pre);
		grayf.copyTo(frame_cur);
	}
}

/***************************************************************
**** generate local shifts *************************************
***************************************************************/
void breath::gen_y_shifts(const cv::Mat frame_pre, const cv::Mat frame_cur, cv::Mat& localshift)
{
	if (frame_pre.empty() || frame_cur.empty())
	{
		localshift = cv::Mat::zeros(bbox.size(), 1, CV_32FC1);
	}
	else
	{
		cv::Mat frame_sub = frame_pre - frame_cur;
		cv::Mat frame_add = frame_pre + frame_cur;

		cv::filter2D(frame_add, dy, CV_32FC1, kernel_dy, cv::Point(-1, -1), 0, cv::BORDER_REPLICATE);
		cv::divide(frame_sub, frame_add + 1e-3, dt);

		cv::multiply(dy, dy, dydy); cv::integral(dydy, idydy, CV_32FC1);
		cv::multiply(dy, dt, dydt);	cv::integral(dydt, idydt, CV_32FC1);


		localshift = cv::Mat::zeros(bbox.size(), 1, CV_32FC1);

		float* idydy_data = (float*)idydy.data;
		float* idydt_data = (float*)idydt.data;
        int bbox_size = bbox.size();
		for (int i = 0; i < bbox_size; i++)
		{
			int x1 = bbox.at(i).x; int x2 = bbox.at(i).x + bbox.at(i).width - 1;
			int y1 = bbox.at(i).y; int y2 = bbox.at(i).y + bbox.at(i).height - 1;

			float sum_dydy = idydy_data[(y2 + 1) * idydy.cols + (x2 + 1)] + idydy_data[(y1)*idydy.cols + (x1)]
				- idydy_data[(y2 + 1) * idydy.cols + (x1)] - idydy_data[(y1)*idydy.cols + (x2 + 1)];

			float sum_dydt = idydt_data[(y2 + 1) * idydt.cols + (x2 + 1)] + idydt_data[(y1)*idydt.cols + (x1)]
				- idydt_data[(y2 + 1) * idydt.cols + (x1)] - idydt_data[(y1)*idydt.cols + (x2 + 1)];

			float a = ((y2 - y1) * (x2 - x1));

			float v = sum_dydt / (sum_dydy + a * 1e-3);

			localshift.at<float>(i, 0) = v;// / (1e-3 + sqrt(u * u + v * v));// ;

		}

	}
}

/***************************************************************
**** generate local shifts *************************************
***************************************************************/
void breath::gen_xy_shifts(const cv::Mat frame_pre, const cv::Mat frame_cur, const cv::Rect roi, cv::Mat& localshift_ang)
{
	if (frame_pre.empty() || frame_cur.empty())
	{
		localshift_ang = cv::Mat::zeros(bbox.size(), 1, CV_32FC1);
	}
	else
	{
		frame_sub = frame_pre - frame_cur;
		frame_add = (frame_pre + frame_cur) / 2;

		cv::filter2D(frame_add, dx, CV_32FC1, kernel_dx, cv::Point(-1, -1), 0, cv::BORDER_REPLICATE);
		cv::filter2D(frame_add, dy, CV_32FC1, kernel_dy, cv::Point(-1, -1), 0, cv::BORDER_REPLICATE);
		cv::divide(frame_sub, frame_add + 1e-3, dt);

		// check RoI
		if (!roi.empty())
		{
			cv::Mat mask = cv::Mat::zeros(dt.size(), CV_32FC1);
			mask(roi & cv::Rect(0, 0, dx.cols, dy.rows)).setTo(1);
			cv::multiply(dt, mask, dt);//dt roi内置为1
		}

		cv::multiply(dy, dy, dydy); cv::integral(dydy, idydy, CV_32FC1);
		cv::multiply(dy, dt, dydt);	cv::integral(dydt, idydt, CV_32FC1);
		cv::multiply(dx, dx, dxdx); cv::integral(dxdx, idxdx, CV_32FC1);
		cv::multiply(dx, dt, dxdt); cv::integral(dxdt, idxdt, CV_32FC1);
		cv::multiply(dx, dy, dxdy); cv::integral(dxdy, idxdy, CV_32FC1);

		cv::integral(dt, idt, CV_32FC1);

		localshift_ang = cv::Mat::zeros(bbox.size(), 1, CV_32FC1);
		localshift_mag = cv::Mat::zeros(bbox.size(), 1, CV_32FC1);
		localdt = cv::Mat::zeros(bbox.size(), 1, CV_32FC1);

        int bbox_size = bbox.size();
		for (int i = 0; i < bbox_size; i++)
		{
			int x1 = bbox.at(i).x; int x2 = bbox.at(i).x + bbox.at(i).width - 1;
			int y1 = bbox.at(i).y; int y2 = bbox.at(i).y + bbox.at(i).height - 1;

			float sum_dydt = idydt.at<float>(y2 + 1, x2 + 1) + idydt.at<float>(y1, x1) - idydt.at<float>(y2 + 1, x1) - idydt.at<float>(y1, x2 + 1);
			float sum_dydy = idydy.at<float>(y2 + 1, x2 + 1) + idydy.at<float>(y1, x1) - idydy.at<float>(y2 + 1, x1) - idydy.at<float>(y1, x2 + 1);
			float sum_dxdt = idxdt.at<float>(y2 + 1, x2 + 1) + idxdt.at<float>(y1, x1) - idxdt.at<float>(y2 + 1, x1) - idxdt.at<float>(y1, x2 + 1);
			float sum_dxdx = idxdx.at<float>(y2 + 1, x2 + 1) + idxdx.at<float>(y1, x1) - idxdx.at<float>(y2 + 1, x1) - idxdx.at<float>(y1, x2 + 1);
			float sum_dxdy = idxdy.at<float>(y2 + 1, x2 + 1) + idxdy.at<float>(y1, x1) - idxdy.at<float>(y2 + 1, x1) - idxdy.at<float>(y1, x2 + 1);
			float sum_dt = idt.at<float>(y2 + 1, x2 + 1) + idt.at<float>(y1, x1) - idt.at<float>(y2 + 1, x1) - idt.at<float>(y1, x2 + 1);

			//float a  = bbox.at(i).width * bbox.at(i).height;
			//float vy = sum_dydt / (1e-3 * a + sum_dydy);
			//float vx = sum_dxdt / (1e-3 * a + sum_dxdx);

			float ux = (-sum_dxdy * sum_dydt + sum_dydy * sum_dxdt) / (sum_dxdx * sum_dydy - sum_dxdy * sum_dxdy + 1e-6);
			float uy = (-sum_dxdy * sum_dxdt + sum_dxdx * sum_dydt) / (sum_dxdx * sum_dydy - sum_dxdy * sum_dxdy + 1e-6);

			std::complex<float> complex(ux, uy);
			localshift_ang.at<float>(i, 0) = std::arg(complex);// (std::log(1 + std::abs(complex))); //(std::exp(std::abs(complex))-1);//  std::tanh(std::arg(complex));
			localshift_mag.at<float>(i, 0) = std::abs(complex);
			localdt.at<float>(i, 0) = 100 * sum_dt / bbox.at(i).area();


			//localshift_ang.at<float>(i, 0) = std::arg(complex) * std::abs(complex);
			//localshift_ang.at<float>(i, 0) = std::tanh(std::arg(complex)) * (std::log(1 + std::abs(complex)));

			//std::cout << std::arg(complex) << "  " << std::tanh(std::arg(complex)) << std::endl;
		}

		// cv::normalize(localshift_mag, localshift_mag, 0, 1, cv::NORM_MINMAX);
		localshift_mag = localshift_mag / (1e-3 + cv::norm(localshift_mag, cv::NORM_L2));
		cv::multiply(localshift_ang, localshift_mag, localshift_ang);
		//localshift_ang = localshift_ang / (1e-3 + cv::norm(localshift_mag, cv::NORM_L2));

	}
}

/***************************************************************
**** generate local traces *************************************
***************************************************************/
void breath::gen_local_traces(const cv::Mat localshift_ang, cv::Mat& localtrace_resp, cv::Mat& localtrace_acti)
{
	//if (localshift_ang.empty()) return;

	// update respiratory traces
	//cv::normalize(localshift_ang, localshift_ang_n, 1, 0, cv::NORM_L2);
	update_buf(localshift_ang, localtrace_ang, motion_len, true);

	// detrend and denoise
	if (localtrace_ang.cols == motion_len)
	{
		// remove non-respiratory components
		localtrace_ang_d = localtrace_ang.clone();
		detrend(localtrace_ang_d, detrend_mat);

		// update local breath & activity traces
		update_buf(localtrace_ang_d, localtrace_resp, localtrace_resp_len, false);
	}

	// update activity traces
	update_buf(localdt, localtrace_acti, localtrace_acti_len, true);
}

/***************************************************************
**** generate global breath signal *****************************
***************************************************************/
void breath::gen_global_breath(const cv::Mat trace, cv::Mat& breath)
{
	if (trace.cols != localtrace_resp_len) return;

	// normalize local signals
	trace_n = trace.clone();


	for (int i = 0; i < trace_n.rows; i++)
	{
		cv::meanStdDev(trace_n.row(i), avg, stddev);
		trace_n.row(i) = (trace_n.row(i) - avg[0]) / (1 + stddev[0]);
	}

	// correct sign
	if (!breath_ref.empty())
	{
		cv::gemm(trace_n, breath_ref, 1, cv::Mat(), 0, trace_ac, cv::GEMM_2_T);
	}
	else
	{
		trace_ac = cv::Mat::ones(trace_n.rows, 1, CV_32FC1);
	}

	// breath signal (weighted combination & normalization)
	
	//cv::divide(trace_ac, cv::norm(trace_ac, cv::NORM_L2) + 1, softmask);
	cv::normalize(trace_ac, softmask, 1, 0, cv::NORM_L2);
	
	// refine softmask
	softmask = refine_mask(softmask);
	
	cv::gemm(softmask, trace_n, 1, cv::Mat(), 0, breath, cv::GEMM_1_T);
	cv::meanStdDev(breath, avg, stddev);
	breath = (breath - avg[0]) / (1 + stddev[0]); // + 1e-6
	
	// update reference breath
	// cv::hconcat(breath_ref.colRange(1, breath_ref.cols), breath.col(breath.cols - 1), breath_ref);
	//cv::hconcat(breath.colRange(1, breath.cols), breath.col(breath.cols - 1), breath_ref);
	//cv::hconcat(breath.colRange(1, breath.cols), cv::Mat::zeros(1, 1, CV_32FC1), breath_ref);

	/*
	// mask quality metric
	update_buf(softmask, softmask_acc, 10 * fps, false);

	quals = cv::Mat::zeros(softmask_acc.rows, 1, CV_32FC1);
	for (int i = 0; i < softmask_acc.rows; i++)
	{
		cv::meanStdDev(softmask_acc.row(i), avg, stddev);
		quals.at<float>(i, 0) = (float)stddev.val[0];
	}

	// cv::sort(quals, quals_sort, cv::SORT_ASCENDING + cv::SORT_EVERY_COLUMN);
	// int topK = (int)(0.2 * quals_sort.rows); // top-20% average energy
	// mask_qual = (float)cv::mean(quals_sort.rowRange(0, topK))[0] * 1;
	mask_qual = (float)cv::mean(quals)[0] * 1;
	// std::cout << "mask quality = " << mask_qual << std::endl;
	*/

}

/***************************************************************
**** detrend signal ********************************************
***************************************************************/
void breath::detrend(cv::Mat& trace, const cv::Mat A)
{
	cv::gemm(trace, A, 1, cv::Mat(), 0, trace);
}

/***************************************************************
**** calculate average breathrate ******************************
***************************************************************/
void breath::calc_breathrate(const cv::Mat breath, const float activity, int& breathrate, float& quality)
{
	if (breath.empty())
	{
		breathrate = 0;
		quality = 0;
		return;
	}

	// zero mean
	cv::subtract(breath, cv::mean(breath), breath_n);

	// hanning windowing
	cv::multiply(breath_n, hann, breath_hann);

	// zero padding
	cv::hconcat(breath_hann, cv::Mat::zeros(breath_hann.rows, fps * 60 - breath_hann.cols, CV_32FC1), breath_zp);

	// spectrum
	spec = gen_spectrum(breath_zp);

	// breath rate
	int rate = -1; double maxval = 0;
	cv::minMaxIdx(spec.t(), 0, &maxval, 0, &rate);

	// breath quality
	breath_qual = (float)maxval; // / (cv::sum(spec).val[0] - maxval);

	quality = breath_qual / mask_qual;
	//std::cout << "ALL qual = " << globaltrace_resprate.cols << std::endl;
	//update_buf(cv::Mat(1, 1, CV_32FC1, (float)rate), globaltrace_resprate, globaltrace_resprate_len, false);

	//std::cout << "QUA = " << quality << std::endl;

	// check and update buffer
	//if (rate <= 5 || rate >= 100 || activity > activity_thr_hig || activity < activity_thr_low)// || quality < qual_thr)
	if (rate <= 5 || rate >= 100)// || quality < qual_thr)
	{
		rate = 0;
		globaltrace_resprate = cv::Mat();
	}
	else
	{
		update_buf(cv::Mat(1, 1, CV_32FC1, (float)rate), globaltrace_resprate, globaltrace_resprate_len, false);
	}

	if (globaltrace_resprate.cols == globaltrace_resprate_len)
	{
		// check resprate buffer contrast (max-min)
		double min_breathrate = -1, max_breathrate = -1;
		cv::minMaxIdx(globaltrace_resprate, &min_breathrate, &max_breathrate);
		int breathrate_dif = (int)(max_breathrate - min_breathrate);

		// calculate average respiratory rate
		breathrate = breathrate_dif < breathrate_minmax_thr ? (int)cv::mean(globaltrace_resprate)[0] : 0;
	}
	else
	{
		breathrate = 0;
	}
}

/***************************************************************
**** generate signal spectrum **********************************
***************************************************************/
cv::Mat breath::gen_spectrum(const cv::Mat trace)
{
	cv::Mat tmp[2] = { trace, cv::Mat::zeros(trace.size(), trace.type()) };
	cv::merge(tmp, 2, fft);
	cv::dft(fft, fft, cv::DFT_SCALE + cv::DFT_COMPLEX_OUTPUT + cv::DFT_ROWS);

	cv::split(fft.colRange(0, floor(fft.cols / 2) - 1), tmp);
	cv::magnitude(tmp[0], tmp[1], fft_mag);

	// release
	tmp->release();

	return fft_mag;
}

/***************************************************************
**** calculate activity ****************************************
***************************************************************/
void breath::calc_activity(const cv::Mat traces, float& activity)
{
	// 如果 traces 矩阵为空，则设置 activity 为 0 并返回
	if (traces.empty())
	{
		activity = 0;
		return;
	}

	// 为每条 trace 计算能量
	energy = cv::Mat(traces.rows, 1, CV_32FC1);
	for (int i = 0; i < traces.rows; i++)
	{
		// 计算每行的平均值和标准差
		cv::meanStdDev(traces.row(i), avg, stddev);
		// 将标准差作为能量存储在 energy 矩阵中
		energy.at<float>(i, 0) = (float)stddev.val[0];
	}

	// 对能量进行排序（从大到小）
	cv::sort(energy, energy_sort, cv::SORT_DESCENDING + cv::SORT_EVERY_COLUMN);

	// 取能量最高的前 50% 的平均能量 [0, 10]
	int topK = (int)(0.5 * energy_sort.rows);
	float energy_topK = (float)cv::mean(energy_sort.rowRange(0, topK))[0];
	// 计算临时活动值
	float activity_tmp = 1 * (cv::exp(std::sqrt(energy_topK)) - 1);

	// 将临时活动值限制在最大值 10
	if (activity_tmp > 10)
	{
		activity_tmp = 10;
	}

	// 更新全局活动追踪缓冲区（用于计算时间上的平均值）
	update_buf(cv::Mat(1, 1, CV_32FC1, (float)activity_tmp), globaltrace_activity, globaltrace_activity_len, false);

	// 计算全局活动的平均值并赋给 activity
	activity = (float)cv::mean(globaltrace_activity).val[0];
}

void breath::update_buf(const cv::Mat val, cv::Mat& buf, int len, bool cumsum_flag)
{
	if (val.empty()) return;

	static cv::Mat temp_buf;

	if (buf.empty())
	{
		val.copyTo(buf);
	}
	else
	{
		if (cumsum_flag == false)
		{
			if (buf.cols < len)
			{
				cv::hconcat(buf, val.col(val.cols - 1), temp_buf);
			}
			else
			{
				cv::hconcat(buf.colRange(1, buf.cols), val.col(val.cols - 1), temp_buf);
			}
		}
		else
		{
			if (buf.cols < len)
			{
				cv::hconcat(buf, buf.col(buf.cols - 1) + val.col(val.cols - 1), temp_buf); // cumsum
			}
			else
			{
				cv::hconcat(buf.colRange(1, buf.cols), buf.col(buf.cols - 1) + val.col(val.cols - 1), temp_buf); // cumsum
			}
		}
		buf = temp_buf.clone();
	}
}


/***************************************************************
**** modify breath shape ***************************************
***************************************************************/
void breath::modify_breathshape(cv::Mat& trace)
{
	if (trace.empty()) return;

	/*
	cv::Scalar avg, stddev;
	cv::meanStdDev(trace, avg, stddev);
	trace = (trace - avg[0]) / (1e-3 + stddev[0]);
	*/

	float a = 4; //2;
	cv::pow(trace, 2, shape);
	cv::divide(1 + (a * a), 1 + (a * a) * shape, shape);
	cv::pow(shape, 0.5, shape);
	cv::multiply(trace, shape, trace);
}

/***************************************************************
**** generate bounding boxes ***********************************
***************************************************************/
void breath::gen_bbox(const int frame_width, const int frame_height, std::vector<cv::Rect>& bbox)
{
	std::vector<int> x_range = std::vector<int>{ 0, frame_width };
	std::vector<int> y_range = std::vector<int>{ 0, frame_height };
    int bbox_size_num = this->bbox_size.size();
	for (int i = 0; i < bbox_size_num; i++)
	{
		for (int x = x_range.at(0); x <= x_range.at(1) - bbox_size.at(i); x = x + floor(bbox_size.at(i) * bbox_step.at(i)))
		{
			for (int y = y_range.at(0); y <= y_range.at(1) - bbox_size.at(i); y = y + floor(bbox_size.at(i) * bbox_step.at(i)))
			{
				bbox.push_back(cv::Rect(x, y, bbox_size.at(i), bbox_size.at(i)));
			}
		}
	}

	x_range.clear();
	y_range.clear();
}

/***************************************************************
**** create detrend matrix *************************************
***************************************************************/
cv::Mat breath::createA(const int framelen, const float lambda)
{
	cv::Mat D = cv::Mat::zeros(framelen - 2, framelen, CV_32FC1);

	for (int y = 0; y < D.rows; y++)
	{
		for (int x = 0; x < D.cols; x++)
		{
			if (y == x)		D.at<float>(y, x) = 1;
			if (y == x - 1) D.at<float>(y, x) = -2;
			if (y == x - 2) D.at<float>(y, x) = 1;
		}
	}

	cv::Mat I = cv::Mat::eye(framelen, framelen, CV_32FC1);

	cv::Mat DD;
	cv::gemm(D, D, (float)(lambda * lambda), cv::Mat(), 0, DD, cv::GEMM_1_T);

	cv::Mat IDD;
	cv::add(I, DD, IDD);

	cv::Mat A = IDD.inv(cv::DECOMP_SVD); // cv::subtract(I, IDD.inv(cv::DECOMP_SVD), A);

	// release local variables
	D.release();
	I.release();
	DD.release();
	IDD.release();

	return A;
}

cv::Mat breath::createC(const int framelen, const float lambda_low, const float lambda_hig)
{
	cv::Mat A_low = createA(framelen, lambda_low);
	cv::Mat A_hig = createA(framelen, lambda_hig);

	cv::Mat I = cv::Mat::eye(framelen, framelen, CV_32FC1);

	cv::Mat C;
	cv::gemm(A_low, I - A_hig, 1, cv::Mat(), 0, C); // C = B * (eye(L) - A);

	I.release();
	A_low.release();
	A_hig.release();

	return C;
}

/***************************************************************
**** create hanning window *************************************
***************************************************************/
cv::Mat breath::create_hann(int size)
{
	cv::Mat hann = cv::Mat(1, size, CV_32FC1);

	for (int i = 0; i < size; i++)
	{
		hann.at<float>(0, i) = 0.5 * (1 - cos((float)2 * (float)(3.14159265358979323846) * i / ((float)size - 1)));
	}

	return hann;
}

void breath::concatenate(const cv::Mat trace, std::vector<float>& breath_signal, const int len)
{
	if (trace.empty()) return;

	if (breath_signal.empty())
	{
		breath_signal.assign((float*)trace.datastart, (float*)trace.dataend);
	}
	else
	{
		breath_signal.push_back(trace.at<float>(0, trace.cols - 1));
	}

	if (breath_signal.size() > len)
	{
		breath_signal.erase(breath_signal.begin());
	}
}

void breath::concatenate(const float activity, std::vector<float>& activity_signal, const int len)
{
	activity_signal.push_back(activity);

	if (activity_signal.size() > len)
	{
		activity_signal.erase(activity_signal.begin());
	}
}


cv::Mat breath::refine_mask(const cv::Mat mask)
{
	if (mask.empty())
	{
		return cv::Mat();
	}
	else
	{
		cv::Mat heatmap = cv::Mat::zeros(frame_size, CV_32FC1);
        int bbox_size = bbox.size();
		for (int i = 0; i < bbox_size; i++)
		{
			cv::add(heatmap(bbox.at(i)), cv::Scalar(mask.at<float>(i, 0)), heatmap(bbox.at(i)));
		}
		cv::divide(heatmap, accumap_global + 1e-6, heatmap);
		//cv::divide(heatmap, accumap + 1e-6, heatmap);

		cv::Mat iheatmap;
		cv::integral(heatmap, iheatmap, CV_32FC1);

		cv::Mat mask_refine = cv::Mat::zeros(mask.size(), CV_32FC1);

		float* iheatmap_data = (float*)iheatmap.data;
		for (int i = 0; i < bbox_size; i++)
		{
			int x1 = bbox.at(i).x; int x2 = bbox.at(i).x + bbox.at(i).width - 1;
			int y1 = bbox.at(i).y; int y2 = bbox.at(i).y + bbox.at(i).height - 1;

			mask_refine.at<float>(i, 0) = iheatmap_data[(y2 + 1) * iheatmap.cols + (x2 + 1)] + iheatmap_data[(y1)*iheatmap.cols + (x1)]
				- iheatmap_data[(y2 + 1) * iheatmap.cols + (x1)] - iheatmap_data[(y1)*iheatmap.cols + (x2 + 1)];
		}
		heatmap.release();
		iheatmap.release();

		return mask_refine;
	}
}

void breath::gen_accumap()
{
	accumap_global = cv::Mat::zeros(frame_size, CV_32FC1);
    int bbox_size = bbox.size();
	for (int i = 0; i < bbox_size; i++)
	{
		cv::add(accumap_global(bbox.at(i)), cv::Scalar(1), accumap_global(bbox.at(i)));
	}
}

cv::Mat breath::plot_heatmap(const cv::Mat frame, const cv::Rect roi)
{
	if (softmask.empty())
	{
		return frame;
	}
	else
	{
		double st = (double)cv::getTickCount();
		cv::Mat heatmap = cv::Mat::zeros(frame.size(), CV_32FC1);
		cv::Mat accumap = cv::Mat::zeros(frame.size(), CV_32FC1);
        int bbox_size = bbox.size();
		for (int i = 0; i < bbox_size; i++)
		{
			cv::add(heatmap(bbox.at(i)), cv::Scalar(softmask.at<float>(i, 0)), heatmap(bbox.at(i)));
			cv::add(accumap(bbox.at(i)), cv::Scalar(1), accumap(bbox.at(i)));
		}
		double en = (double)cv::getTickCount();
		double T = (en - st) / cv::getTickFrequency();
		std::cout << "TTTTTTTTTTT = " << T << std::endl;

		cv::divide(heatmap, accumap + 1e-6, heatmap);

		cv::normalize(heatmap, heatmap, 0, 255, cv::NORM_MINMAX, CV_32FC1);
		heatmap.convertTo(heatmap, CV_8UC1);
		cv::applyColorMap(heatmap, heatmap, cv::COLORMAP_JET);

		cv::Mat frame_heatmap;
		if (frame.channels() == 1)
		{
			cv::cvtColor(frame, frame_heatmap, cv::COLOR_GRAY2RGB);
		}
		else
		{
			frame.copyTo(frame_heatmap);
		}

		cv::addWeighted(heatmap, 0.25, frame_heatmap, 0.75, 0, frame_heatmap);

		return frame_heatmap;
	}
}



cv::Mat breath::plot_signal(const cv::Mat im, const std::vector<float> breath_signal, const std::vector<float> quality_signal)
{
	cv::Mat result;
	cv::Mat panel;
	if (breath_signal.size() == 0)
	{
		panel = cv::Mat::ones(90, 320, CV_8UC3);
		cv::vconcat(im, panel, result);

		return result;
	}
	else
	{
		// define parameters
		int limit = 200, H = floor(im.rows / 2), W = im.cols;

		int   x_offset = breath_signal.size() < limit ? 0 : breath_signal.size() - limit;
		float x_scale = (float)W / limit;

		float y_max = *max_element(breath_signal.begin() + x_offset, breath_signal.end());
		float y_min = *min_element(breath_signal.begin() + x_offset, breath_signal.end());
		float y_offset = 20;
		float y_scale = ((float)H - 2 * y_offset) / (y_max - y_min + 0.00001);

		cv::Mat panel = cv::Mat(H, W, CV_8UC3, cv::Scalar(255, 255, 255));

		for (int idx = x_offset; idx < breath_signal.size() - 1; idx++)
		{
			cv::Point2f pt1((idx - x_offset) * x_scale, (y_max - breath_signal[idx]) * y_scale + y_offset);
			cv::Point2f pt2((idx - x_offset + 1) * x_scale, (y_max - breath_signal[idx + 1]) * y_scale + y_offset);
			cv::line(panel, pt1, pt2, cv::Scalar::all(0), 2, 8, 0);
		}

		cv::Mat result;
		cv::vconcat(im, panel, result);

		return result;
	}
}