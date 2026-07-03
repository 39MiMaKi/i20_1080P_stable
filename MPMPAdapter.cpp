/*!
******************************************************************************
 * @file                                                                    \n
 * Copyright (c) 2026, 深圳迈瑞生物医疗电子有限公司 All rights reserved。   \n
 * 文件描述:                                                                \n
 *         用于适配通讯协议库的通信端口初始化、发送、接收实现               \n
 * 历史记录:                                                                \n
 *  <作者>              <时间>               <版本>              <描述>     \n
 * wangjianhua           2026-5-27                                新建      \n
******************************************************************************
 */
//#include "CommPortUartParameterServiceWithMonitor.h"

#include "plug_in.h"
#include <mutex>
#include <cstring>
#include <stdio.h>

extern FpMindrayUartSend fpMindrayUartSend;
extern FpMindrayUartRecvRegister fpMindrayUartRecvRegister;
extern void LOG(const char *fmt, ...);

static bool s_mindray_port_opened = false;

#define RECV_BUF_SIZE 2048
static unsigned char s_recv_buffer[RECV_BUF_SIZE];
static unsigned int s_recv_head = 0;
static unsigned int s_recv_tail = 0;
static std::mutex s_recv_mutex;

static unsigned int recv_buf_used() {
    return (s_recv_head - s_recv_tail + RECV_BUF_SIZE) % RECV_BUF_SIZE;
}

static unsigned int recv_buf_write(const unsigned char *data, unsigned int len) {
    if (len == 0) return 0;
    std::lock_guard<std::mutex> lock(s_recv_mutex);
    unsigned int free = RECV_BUF_SIZE - 1 - recv_buf_used();
    unsigned int to_write = len > free ? free : len;
    if (s_recv_head + to_write <= RECV_BUF_SIZE) {
        memcpy(s_recv_buffer + s_recv_head, data, to_write);
    } else {
        unsigned int first_part = RECV_BUF_SIZE - s_recv_head;
        memcpy(s_recv_buffer + s_recv_head, data, first_part);
        memcpy(s_recv_buffer, data + first_part, to_write - first_part);
    }
    s_recv_head = (s_recv_head + to_write) % RECV_BUF_SIZE;
    return to_write;
}

static unsigned int recv_buf_read(unsigned char *buf, unsigned int len) {
    if (len == 0) return 0;
    std::lock_guard<std::mutex> lock(s_recv_mutex);
    unsigned int used = recv_buf_used();
    unsigned int to_read = len > used ? used : len;
    if (s_recv_tail + to_read <= RECV_BUF_SIZE) {
        memcpy(buf, s_recv_buffer + s_recv_tail, to_read);
    } else {
        unsigned int first_part = RECV_BUF_SIZE - s_recv_tail;
        memcpy(buf, s_recv_buffer + s_recv_tail, first_part);
        memcpy(buf + first_part, s_recv_buffer, to_read - first_part);
    }
    s_recv_tail = (s_recv_tail + to_read) % RECV_BUF_SIZE;
    return to_read;
}

extern "C" int RecvCb(const uint8_t *data, int len);

int RecvCb(const uint8_t *data, int len) {
    if (data && len > 0) {
        LOG("[MINDRay] RecvCb: received %d bytes", len);
        recv_buf_write((const unsigned char*)data, len);
    }
    return len;
}

/*!                                                                              
******************************************************************************
 * 函数原型: BOOL MPMPOpenPort()                                            \n
 * 函数描述:                                                                \n
 *           适配:初始化通信端口,MPM的串口属性为:波特率为102000bps          \n
 * 			 起始位（1bit）＋数据位（8bit）＋偶校验（1bit）＋停止位（1bit） \n
 * 输入:                                                                    \n
 *           void                                                           \n
 * 输出:                                                                    \n
 * 返回:     int:暂未判断成功与失败,默认成功                                \n
 * 历史记录:                                                                \n
 * <作者>                  <时间>                    <描述>                 \n
 * wangjianhua           2026-5-27                    新建                  \n
******************************************************************************
 */
extern "C" {

int MPMPOpenPort()
{
    LOG("[MINDRay] MPMPOpenPort: called");
    if (s_mindray_port_opened) {
        LOG("[MINDRay] MPMPOpenPort: already opened");
        return 1;
    }
    if (fpMindrayUartRecvRegister) {
        int ret = fpMindrayUartRecvRegister(RecvCb);
        LOG("[MINDRay] MPMPOpenPort: fpMindrayUartRecvRegister(RecvCb) ret=%d", ret);
        if (ret == 0) {
            s_mindray_port_opened = true;
            LOG("[MINDRay] MPMPOpenPort: opened successfully");
            return 1;
        }
    } else {
        LOG("[MINDRay] MPMPOpenPort: fpMindrayUartRecvRegister is NULL!");
    }
    return 0;
}

void MPMPSendData(void* host, unsigned char* data, unsigned int dataLen)
{
    if (fpMindrayUartSend) {
        fpMindrayUartSend(data, dataLen);
        LOG("[MINDRay] MPMPSendData: sent %d bytes", dataLen);
    } else {
        LOG("[MINDRay] MPMPSendData: fpMindrayUartSend is NULL!");
    }
}

signed int MPMPReceiveData(unsigned char* buf, unsigned int num)
{
    int ret = recv_buf_read(buf, num);
    if (ret > 0) {
        LOG("[MINDRay] MPMPReceiveData: read %d bytes", ret);
    }
    return ret;
}

}
