#pragma once
#include <iostream>
#include <atomic>
#include <chrono>

template <typename ElemType>
struct qnode {
    std::atomic<qnode*> _next;
    ElemType _data;

    qnode() : _next(nullptr) {}
    qnode(const ElemType& data) : _data(data), _next(nullptr) {} // 提供一个用于初始化数据的构造函数
};

template <typename ElemType>
class lock_free_queue {
private:
    std::atomic<qnode<ElemType>*> _head;
    std::atomic<qnode<ElemType>*> _tail;
    std::atomic<int> _count;  // 原子计数器

public:
    lock_free_queue() {
        _head = _tail = new qnode<ElemType>;
        _count = 0;  // 初始化计数器
    }

    ~lock_free_queue() {
        clear();
        delete _head.load();
    }

    void push_back(const ElemType& e) {
        qnode<ElemType>* p = new qnode<ElemType>(e);

        qnode<ElemType>* old_t;
        qnode<ElemType>* expected = nullptr;
        do {
            old_t = _tail.load();
            while (old_t->_next.load() != nullptr) {  // 如果当前尾节点的 _next 不为 nullptr，说明有其他线程在添加元素
                _tail.compare_exchange_weak(old_t, old_t->_next.load());  // 更新尾节点为下一个节点
                old_t = _tail.load();  // 重新获取尾节点
            }
            expected = nullptr;  // 重新设置期望的值为nullptr
        } while (!old_t->_next.compare_exchange_weak(expected, p));  // 尝试将新节点添加到尾节点的 _next 上

        _tail.compare_exchange_strong(old_t, p);
        _count.fetch_add(1, std::memory_order_relaxed);  // 增加计数器
    }

    bool pop_front(ElemType& e) {
        qnode<ElemType>* head;
        qnode<ElemType>* next;

        do {
            head = _head.load();
            next = head->_next.load();

            if (next == nullptr) {
                return false;
            }

            e = next->_data;
        } while (!_head.compare_exchange_strong(head, next));

        delete head;
        _count.fetch_sub(1, std::memory_order_relaxed);  // 减少计数器
        return true;
    }

    bool pop_front_clone(ElemType& e) {
        qnode<ElemType>* head;
        qnode<ElemType>* next;

        do {
            head = _head.load();
            next = head->_next.load();

            if (next == nullptr) {
                return false; // 队列为空
            }

            e = next->_data.clone(); // 深拷贝数据
        } while (!_head.compare_exchange_strong(head, next));

        delete head; // 删除旧的头节点
        _count.fetch_sub(1, std::memory_order_relaxed); // 减少计数器
        return true;
    }


    bool empty() const {
        return _head.load()->_next.load() == nullptr;
    }

    int size() const {
        return _count.load(std::memory_order_relaxed);
    }

    void clear() {
        ElemType e;
        while (pop_front(e));
    }
};
