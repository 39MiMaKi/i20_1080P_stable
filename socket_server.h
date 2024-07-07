#ifndef SOCKET_SERVER_H
#define SOCKET_SERVER_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/types.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <atomic>
#include <functional>
#include <iostream>
#include "Communication_protocol.h"

#define MAX_RECONNECT_ATTEMPTS 5
#define RECONNECT_DELAY 5 // 5 seconds delay

class socket_server {
public:
    enum ConnectionStatus {
        CONNECTED,
        DISCONNECTED,
        RECONNECTING
    };

    socket_server(const int port);
    ~socket_server();

    void run();
    void stop();

    bool is_connected() const;
    ConnectionStatus get_connection_status() const;

    int send_data(const char* buff, int len);
    int recv_data(char* buff, int len);

    void set_disconnect_callback(std::function<void()> callback);

private:
    int listen_socket;
    int client_socket;
    struct sockaddr_in server_addr;
    struct sockaddr_in client_addr;

    std::atomic<bool> running;
    std::atomic<bool> connected;
    std::atomic<ConnectionStatus> connection_status;
    void on_connection_issue();

    const int MAX_RETRIES = 3;  // Maximum reconnect attempts
    const int RETRY_INTERVAL = 5;  // Retry interval (seconds)

    void close_all_sockets();

    std::function<void()> on_disconnect;  // Callback when connection is lost
};

#endif // SOCKET_SERVER_H
