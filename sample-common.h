/*
 * sample-common.h
 *
 * Copyright (C) 2014 Ingenic Semiconductor Co.,Ltd
 */

#ifndef __SAMPLE_COMMON_H__
#define __SAMPLE_COMMON_H__

#include <imp/imp_common.h>
#include <imp/imp_osd.h>
#include <imp/imp_framesource.h>
#include <imp/imp_isp.h>
#include <imp/imp_encoder.h>
#include <unistd.h>
#include "parameter.h"

#ifdef __cplusplus
#if __cplusplus
extern "C"
{
#endif
#endif /* __cplusplus */

/******************************************** Sensor Attribute Table *********************************************/
/* 		NAME		I2C_ADDR		RESOLUTION		Default_Boot			        							*/
/* 		gc2053		0x37 			1920*1080		0:25fps_dvp 1:15fps_dvp	2:25fps_mipi						*/
/* 		jxf35		0x40 			1920*1080		0:25fps_mipi 1:25fps_dvp 3:60fps_mipi						*/
/* 		jxf37		0x40 			1920*1080		0:25fps_dvp 1:25fps_mipi									*/
/* 		imx327		0x36 			1920*1080		0:25fps 1:25fps_2dol										*/
/* 		imx335		0x1a 			2592*1944		0:15fps 1:25fps												*/
/* 		imx415		0x1a 			3840*2160		0:15fps														*/
/* 		os04b10		0x3c 			2560*1440		0:25fps	1:20fps												*/
/* 		os05a10		0x36 			2592*1944		0:12fps	1:15fps 2:25fps 3:30fps 4:40fps						*/
/* 		os08a10		0x36 			3840*2160		0:15fps	1:25fps												*/
/* 		sc2335		0x30 			1920*1080		0:25fps														*/
/* 		sc3235		0x30 			2304*1296		0:25fps														*/
/* 		sc3335		0x30 			2304*1296		0:25fps_mipi 1:25fps_dvp									*/
/* 		sc4335		0x30 			2560*1440		0:25fps_mipi 												*/
/* 		sc8238		0x30 			3840*2160		0:15fps 1:25fps												*/
/******************************************** Sensor Attribute Table *********************************************/


/* first sensor */
#define FIRST_SNESOR_NAME            "imx662"            //sensor name (match with snesor driver name)
#define    FIRST_I2C_ADDR                0x1a                //sensor i2c address
#define    FIRST_I2C_ADAPTER_ID        1                    //sensor controller number used (0/1/2/3)
#define FIRST_SENSOR_WIDTH            RAW_WIDTH                //sensor width
#define FIRST_SENSOR_HEIGHT            RAW_HEIGHT                //sensor height
#define    FIRST_RST_GPIO                GPIO_PC(27)            //sensor reset gpio
#define    FIRST_PWDN_GPIO                -1                    //sensor pwdn gpio
#define    FIRST_POWER_GPIO            -1                    //sensor power gpio
#define    FIRST_SENSOR_ID                0                    //sensor index
#define    FIRST_VIDEO_INTERFACE        IMPISP_SENSOR_VI_MIPI_CSI0    //sensor interface type (dvp/csi0/csi1)
#define    FIRST_MCLK                    IMPISP_SENSOR_MCLK1        //sensor clk source (mclk0/mclk1/mclk2)
#define    FIRST_DEFAULT_BOOT            1                    //sensor default mode(0/1/2/3/4) frameRate range

#define TAG "Sample-ibabyI20"//Used to print logs

int sample_system_init();

int sample_system_exit();

int sample_framesource_streamon(int chn_num);

int sample_framesource_streamoff(int chn_num);

int sample_framesource_init(int chn_num, IMPFSChnAttr *imp_chn_attr);

int sample_framesource_exit(int chn_num);

#ifdef __cplusplus
#if __cplusplus
}
#endif
#endif /* __cplusplus */

#endif /* __SAMPLE_COMMON_H__ */
