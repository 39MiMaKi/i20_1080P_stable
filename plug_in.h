#ifndef PlugIn_H_
#define PlugIn_H_
#include <stdint.h>


extern "C"{
    //获取插件信息
    typedef const char* (*FpGetPluginInfo)();
    //获取插件版本号
    typedef int (*FpGetPluginVer)();

    typedef void (*FpOnPluginUnInit)();
    typedef void (*FpOnP2pReadBreathe)(int conid,uint8_t* data, int len);
    typedef int  (*FpOnP2pWriteBreathe)(int conid,uint8_t* data, int len);

    typedef int (*FpOnBreatheCmd)(int cmd, uint8_t *data, int len);
    typedef int  (*FpOnFileNotity)(const char* data);
    typedef int (*FpMindrayUartSend)(const uint8_t *data,int len);
    typedef int (*FpMindrayUartRecvRegister)(int (*cb)(const uint8_t *data,int len));
    struct PluginInfo
    {
        //内部调用,不能使用
        void *handle;
        FpGetPluginInfo fpGetPluginInfo;
        FpGetPluginVer  fpGetPluginVer;
        //由插件提供
        FpOnFileNotity      fpOnFileNotity;
        //由插件提供
        FpOnBreatheCmd      fpOnBreatheCmd;
        //由程序提供
        FpOnP2pWriteBreathe fpOnP2pWriteBreathe;

        FpOnPluginUnInit    fpOnPluginUnInit;

        FpMindrayUartSend fpMindrayUartSend;
        FpMindrayUartRecvRegister fpMindrayUartRecvRegister;
        int pluginApiVersion;
    };

    //插件初始化返回0 表示失败
    typedef int  (*FpOnPluginInit)(PluginInfo* plugin);

    //so 都必须要提供c的函数   int OnPluginInit(PluginInfo* plugin).
}

#endif
