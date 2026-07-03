#ifndef MINDRAY_ADAPTER_H_
#define MINDRAY_ADAPTER_H_

extern "C" {
    int MPMPOpenPort();
    void MPMPSendData(void* host, unsigned char* data, unsigned int dataLen);
    signed int MPMPReceiveData(unsigned char* buf, unsigned int num);
}

#endif
