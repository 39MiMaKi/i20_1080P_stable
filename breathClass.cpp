#include <poll.h>

#include "breathClass.h"
#include "debayer.h"
#include "Mat2Img.h"
#include "socketClient.h"

#include <imp/imp_log.h>
#include <imp/imp_common.h>
#include <imp/imp_framesource.h>
#include <imp/imp_isp.h>


extern struct chn_conf chn[];
int run_flag = 0;
std::mutex mtx;
std::deque<cv::Mat> im_buf_to_pc;

void bypass_isp_modules()
{
	int ret = 0;
	IMPISPModuleCtl ctl;

	ret = IMP_ISP_Tuning_GetModuleControl(IMPVI_MAIN, &ctl);
	std::cout << "ret: " << ret  << "  bitBypassBLC: " << ctl.bitBypassBLC << "  bitBypassLSC: " << ctl.bitBypassLSC << "  bitBypassAWB0: " << ctl.bitBypassAWB0 << "  bitBypassWDR: " << ctl.bitBypassWDR << "  bitBypassDPC: " << ctl.bitBypassDPC << "  bitBypassGIB: " << ctl.bitBypassGIB << "  bitBypassAWB1: " << ctl.bitBypassAWB1 << "  bitBypassADR: " << ctl.bitBypassADR << "  bitBypassDMSC: " << ctl.bitBypassDMSC << "  bitBypassCCM: " << ctl.bitBypassCCM << "  bitBypassGAMMA: " << ctl.bitBypassGAMMA << "  bitBypassDEFOG: " << ctl.bitBypassDEFOG << "  bitBypassCSC: " << ctl.bitBypassCSC << "  bitBypassMDNS: " << ctl.bitBypassMDNS << "  bitBypassYDNS: " << ctl.bitBypassYDNS << "  bitBypassBCSH: " << ctl.bitBypassBCSH << "  bitBypassCLM: " << ctl.bitBypassCLM << "  bitBypassYSP: " << ctl.bitBypassYSP << "  bitBypassSDNS: " << ctl.bitBypassSDNS << "  bitBypassCDNS: " << ctl.bitBypassCDNS << "  bitBypassHLDC: " << ctl.bitBypassHLDC << "  bitBypassLCE: " << ctl.bitBypassLCE << std::endl;
	
	// ctl.bitBypassAWB0 = 1;
	// ctl.bitBypassAWB1 = 1;
	ctl.bitBypassDEFOG = 1;
	ctl.bitBypassMDNS = 1;
	ctl.bitBypassYDNS = 1;
	ctl.bitBypassBCSH = 1;
	ctl.bitBypassYSP = 1;
	ctl.bitBypassSDNS = 1;
	ctl.bitBypassCDNS = 1;
	ctl.bitBypassADR = 1;
	ret = IMP_ISP_Tuning_SetModuleControl(IMPVI_MAIN, &ctl);
	std::cout << "ret2: " << ret  << "  bitBypassBLC: " << ctl.bitBypassBLC << "  bitBypassLSC: " << ctl.bitBypassLSC << "  bitBypassAWB0: " << ctl.bitBypassAWB0 << "  bitBypassWDR: " << ctl.bitBypassWDR << "  bitBypassDPC: " << ctl.bitBypassDPC << "  bitBypassGIB: " << ctl.bitBypassGIB << "  bitBypassAWB1: " << ctl.bitBypassAWB1 << "  bitBypassADR: " << ctl.bitBypassADR << "  bitBypassDMSC: " << ctl.bitBypassDMSC << "  bitBypassCCM: " << ctl.bitBypassCCM << "  bitBypassGAMMA: " << ctl.bitBypassGAMMA << "  bitBypassDEFOG: " << ctl.bitBypassDEFOG << "  bitBypassCSC: " << ctl.bitBypassCSC << "  bitBypassMDNS: " << ctl.bitBypassMDNS << "  bitBypassYDNS: " << ctl.bitBypassYDNS << "  bitBypassBCSH: " << ctl.bitBypassBCSH << "  bitBypassCLM: " << ctl.bitBypassCLM << "  bitBypassYSP: " << ctl.bitBypassYSP << "  bitBypassSDNS: " << ctl.bitBypassSDNS << "  bitBypassCDNS: " << ctl.bitBypassCDNS << "  bitBypassHLDC: " << ctl.bitBypassHLDC << "  bitBypassLCE: " << ctl.bitBypassLCE << std::endl;

	ret = IMP_ISP_Tuning_GetModuleControl(IMPVI_MAIN, &ctl);
	std::cout << "ret3: " << ret  << "  bitBypassBLC: " << ctl.bitBypassBLC << "  bitBypassLSC: " << ctl.bitBypassLSC << "  bitBypassAWB0: " << ctl.bitBypassAWB0 << "  bitBypassWDR: " << ctl.bitBypassWDR << "  bitBypassDPC: " << ctl.bitBypassDPC << "  bitBypassGIB: " << ctl.bitBypassGIB << "  bitBypassAWB1: " << ctl.bitBypassAWB1 << "  bitBypassADR: " << ctl.bitBypassADR << "  bitBypassDMSC: " << ctl.bitBypassDMSC << "  bitBypassCCM: " << ctl.bitBypassCCM << "  bitBypassGAMMA: " << ctl.bitBypassGAMMA << "  bitBypassDEFOG: " << ctl.bitBypassDEFOG << "  bitBypassCSC: " << ctl.bitBypassCSC << "  bitBypassMDNS: " << ctl.bitBypassMDNS << "  bitBypassYDNS: " << ctl.bitBypassYDNS << "  bitBypassBCSH: " << ctl.bitBypassBCSH << "  bitBypassCLM: " << ctl.bitBypassCLM << "  bitBypassYSP: " << ctl.bitBypassYSP << "  bitBypassSDNS: " << ctl.bitBypassSDNS << "  bitBypassCDNS: " << ctl.bitBypassCDNS << "  bitBypassHLDC: " << ctl.bitBypassHLDC << "  bitBypassLCE: " << ctl.bitBypassLCE << std::endl;
}

void run_demo()
{	
	// open camera
	int chnNum = 0;//0,3
	double ratio = 0.75; // downsize frame
	IMPFrameInfo* frame = NULL;
	int frame_num = 20 * 3 * 60;
	debayer db;

	IMP_FrameSource_SetFrameDepth(chnNum, 1);  // needed?

	// reading
	double t1 = (double)cv::getTickCount();
	for (int frame_idx = 0; frame_idx < frame_num; frame_idx++)
	{
		// calculate FPS
		double t2 = (double)cv::getTickCount();
		double t_diff = (t2 - t1) / cv::getTickFrequency();
		double fps = frame_idx / t_diff;
		

		// read video frame
		IMP_FrameSource_GetFrame(chnNum, &frame);

		// preprocessing
		cv::Mat yuv420 = cv::Mat(720 * 3 / 2, 1280, CV_8UC1,  (void *)frame->virAddr);
		cv::Mat im = db.convert_yuv(yuv420);
		cv::resize(im, im, cv::Size(), ratio, ratio, cv::INTER_AREA);
		// cv::cvtColor(im, im, cv::COLOR_YCrCb2RGB);
		
		// release video frame
		IMP_FrameSource_ReleaseFrame(chnNum, frame);

		// send frame data to PC
		if (!im.empty())
		{
			mtx.lock();
			im_buf_to_pc.push_back(im);
			mtx.unlock();
		}

		// std::cout << "frame_idx = " << frame_idx + 1 << ", fps = " << fps << std::endl;
	}

	IMP_FrameSource_SetFrameDepth(chnNum, 0);  // needed?
	// usleep(3*1000*1000); // needed?

	while (im_buf_to_pc.size() > 0) {
		std::cout << "Wating pc thread..." << std::endl;
		usleep(1000 * 1000);
	}

	run_flag = 0;

	std::cout << "Done" << std::endl;
}

void send_to_pc()
{
	char ipAdr[50] = "192.168.0.109";
	int PORT = 6666;
	SocketMatTransmissionClient socket;

	// set up socket connection
	while (socket.socketConnect(ipAdr, PORT) != 1)
	{
		usleep(1000); // 1 millisecond
	}
	printf("socket connect successful!\n");

	run_flag = 1; // change flag

	// send image data
	// int idx = 0;
	while (1)
	{
		if(im_buf_to_pc.size() > 0)
		{
			cv::Mat im = im_buf_to_pc.at(0).clone(); 

			if (socket.transmitImg(im) == 1)
			{
				mtx.lock();
				im_buf_to_pc.pop_front();
				mtx.unlock();
				// std::cout << "sent to pc frame_idx = " << idx + 1 << std::endl;
				// idx++;
			}
			else
			{
				// std::cout << "failed to send to pc frame_idx = " << idx + 1 << std::endl;
			}
		} 
		else
		{
			// std::cout << "pc frame_idx222222222222 = " << idx + 1 << std::endl;
			usleep(1000 * 10); // 10 millisecond
		}
		
		if (run_flag == 0)
		{
			socket.socketDisconnect();
			break;
		}
	}
}

int  breathClass::breathDetect()
{
	std::thread T(&send_to_pc);
	T.detach();

	// bypass_isp_modules();
	run_demo();

	return 0;
}
