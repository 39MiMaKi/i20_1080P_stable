#include "socket_client.h"

socket_client::socket_client(const int port, const char* IP) 
{
    this->server_addr.sin_family = AF_INET;
    this->server_addr.sin_port = htons(port);
   // this->server_addr.sin_addr.S_un.S_addr = inet_addr(IP);

    //CInitSock(2, 2);//设置版本信息

    socket_client::socket_of_server = socket(AF_INET, SOCK_STREAM, 0);// 创建套节字 

    if (socket_client::socket_of_server < 0)
    {
        printf(" Failed socket() \n");
        return;
    }

    if (inet_pton(AF_INET, IP, &server_addr.sin_addr) <= 0)
    {
        printf("inet_pton error for %s\n", IP);
        return;
    }

    if (connect(socket_client::socket_of_server, (const struct sockaddr*)&(socket_client::server_addr), sizeof(socket_client::server_addr)) < 0)
    {
        printf(" Failed connect() \n");
        return;
    }

    printf("connect successful!\n");
}

void socket_client::socket_close()
{
    close(socket_client::socket_of_server);// 关闭套节字 
}

int socket_client::send_data(const char* buff, int len)
{
    if (send(socket_client::socket_of_server, buff, len, MSG_NOSIGNAL) < 0)
    {
        printf("send msg error: %s(errno :%d)\n", strerror(errno), errno);
        return -1;
    }
    
    //sendto(socket_client::socket_of_server, buff, len, 0, (const struct sockaddr*)&(socket_client::server_addr), sizeof(socket_client::server_addr));
    
    return 1;
}
