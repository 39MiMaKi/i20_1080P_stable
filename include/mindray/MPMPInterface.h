#ifndef  MPM_PROTOCOL_INTERFACE_H
#define  MPM_PROTOCOL_INTERFACE_H

typedef struct
{
	unsigned char  mPulseBeep;  //脉搏音缓冲区:暂未使用
	unsigned char  mBarBuff;    //棒图缓冲区:暂未使用
	unsigned char  mWaveBuff;   //体积描记图缓冲区:数据范围[0,100]
}SpO2Waveform;

typedef struct
{
    unsigned short mEcgData[8]; //8通道ECG波形:肢体1 肢体2 V1-V6.12BIT数据范围0-2047,分辨率为204.8lsb/mv
    unsigned char  mRespData;   //RESP波形:数据范围0-255
}ECG_RESP_DATA;

/*!                                                                              
******************************************************************************
 * 函数原型: void InitMPMProtocol(unsigned int tickMs)                      \n
 * 函数描述:                                                                \n
 *           初始化MPM协议库,使用MPM协议前必须调用进行初始化                \n
 * 输入:                                                                    \n
 *           unsigned int tickMs:MPM协议节拍,单位ms.建议设置为10ms          \n
 * 输出:                                                                    \n
 * 返回:     void                                                           \n
 * 历史记录:                                                                \n
 * <作者>                  <时间>                    <描述>                 \n
 * wangjianhua           2026-5-27                    新建                  \n
******************************************************************************
 */
extern void InitMPMProtocol(unsigned int tickMs);
/*!                                                                              
******************************************************************************
 * 函数原型: void MPMPOnTick()                                              \n
 * 函数描述:                                                                \n
 *           MPM协议库节拍器,使用MPM协议必须定时(根据初始化设置的时间tickMs)\n
 *           进行调用                                                       \n
 * 输入:                                                                    \n
 *           void                                                           \n
 * 输出:                                                                    \n
 * 返回:     void                                                           \n
 * 历史记录:                                                                \n
 * <作者>                  <时间>                    <描述>                 \n
 * wangjianhua           2026-5-27                    新建                  \n
******************************************************************************
 */
extern void MPMPOnTick();
/*!                                                                              
******************************************************************************
 * 函数原型: void MPMPSetSpo2WaveData(SpO2Waveform waveData)                \n
 * 函数描述:                                                                \n
 *           60Hz:用于显示的血氧体积波.                                     \n
 *           可以60HZ调用,也可以1秒调60次,但调用频率低时波形会卡顿或补直线  \n
 *           建议均匀逐点送数据                                             \n 
 * 输入:                                                                    \n
 *           SpO2Waveform waveData:待发送血氧体积波                         \n
 * 输出:                                                                    \n
 * 返回:     void                                                           \n
 * 历史记录:                                                                \n
 * <作者>                  <时间>                    <描述>                 \n
 * wangjianhua           2026-5-27                    新建                  \n
******************************************************************************
 */
extern void MPMPSetSpo2WaveData(SpO2Waveform waveData);
/*!                                                                              
******************************************************************************
 * 函数原型: void MPMPSetSpO2PulseRate(signed short pr)                     \n
 * 函数描述:                                                                \n
 *           1Hz设置:SpO2脉率                                               \n
 *           1Hz进行调用                                                    \n
 * 输入:                                                                    \n
 *           signed short pr:脉率,无效值为0x1FF                             \n
 * 输出:                                                                    \n
 * 返回:     void                                                           \n
 * 历史记录:                                                                \n
 * <作者>                  <时间>                    <描述>                 \n
 * wangjianhua           2026-5-27                    新建                  \n
******************************************************************************
 */
extern void MPMPSetSpO2PulseRate(signed short pr);
/*!                                                                              
******************************************************************************
 * 函数原型: void MPMPSetEcgRespWaveData(ECG_RESP_DATA waveData)            \n
 * 函数描述:                                                                \n
 *           500Hz:用于显示的ECG与RESP波形                                  \n
 *           可以500HZ调用,也可以1秒调500次,但调用频率低时波形会卡顿或补直线\n
 *           建议均匀逐点送数据                                             \n 
 * 输入:                                                                    \n
 *           ECG_RESP_DATA waveData:待发送ECG与RESP波形                     \n
 * 输出:                                                                    \n
 * 返回:     void                                                           \n
 * 历史记录:                                                                \n
 * <作者>                  <时间>                    <描述>                 \n
 * wangjianhua           2026-5-27                    新建                  \n
******************************************************************************
 */
extern void MPMPSetEcgRespWaveData(ECG_RESP_DATA waveData);
/*!                                                                              
******************************************************************************
 * 函数原型: void MPMPSetEcgCurrentHr(signed short hr)                      \n
 * 函数描述:                                                                \n
 *           1Hz设置:心率                                                   \n
 *           1Hz进行调用                                                    \n
 * 输入:                                                                    \n
 *           signed short hr:心率,无效值为-100                              \n
 * 输出:                                                                    \n
 * 返回:     void                                                           \n
 * 历史记录:                                                                \n
 * <作者>                  <时间>                    <描述>                 \n
 * wangjianhua           2026-5-27                    新建                  \n
******************************************************************************
 */
extern void MPMPSetEcgCurrentHr(signed short hr);
/*!                                                                              
******************************************************************************
 * 函数原型: void MPMPSetRespCurrentRate(signed short rate)                      \n
 * 函数描述:                                                                \n
 *           1Hz设置:呼吸率                                                 \n
 *           1Hz进行调用                                                    \n
 * 输入:                                                                    \n
 *           signed short rate:呼吸率,无效值为-100                          \n
 * 输出:                                                                    \n
 * 返回:     void                                                           \n
 * 历史记录:                                                                \n
 * <作者>                  <时间>                    <描述>                 \n
 * wangjianhua           2026-5-27                    新建                  \n
******************************************************************************
 */
extern void MPMPSetRespCurrentRate(signed short rate);

#endif

