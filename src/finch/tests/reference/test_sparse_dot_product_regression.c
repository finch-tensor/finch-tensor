
#ifdef _WIN32
    #define FINCH_EXPORT __declspec( dllexport )
#else
    #define FINCH_EXPORT
#endif

#include <stdint.h>
typedef void* (*fptr)( void**, uint64_t );
struct CNumpyBuffer {
    void* arr;
    void* data;
    uint64_t length;
    fptr resize;
};
struct C_ElementLevelFType {
    struct CNumpyBuffer* val;
};
#include <stdbool.h>
struct C_SparseListLevelFType {
    struct C_ElementLevelFType* lvl;
    int64_t dimension;
    struct CNumpyBuffer* ptr;
    struct CNumpyBuffer* idx;
    int64_t qos_fill;
    int64_t qos_stop;
    int64_t prev_pos;
    bool frozen;
};
struct C_CTuple {
    int64_t element_0;
};
struct C_FiberTensorFType {
    struct C_SparseListLevelFType* lvl;
    struct C_CTuple shape;
    int64_t pos;
};
struct C_BufferizedNDArray {
    struct CNumpyBuffer* val;
};
#include <stddef.h>
struct C_CTuple_2 {
    struct C_BufferizedNDArray* element_0;
};
FINCH_EXPORT struct C_CTuple_2 main_(struct C_FiberTensorFType _A_11_9, struct C_FiberTensorFType _A_12_12, struct C_BufferizedNDArray* _A_5_15) {
    struct C_FiberTensorFType __A_11_10 = _A_11_9;
    struct CNumpyBuffer* __A_11_10_lvl_lvl_val_slot = __A_11_10.lvl->lvl->val;
    double* __A_11_10_lvl_lvl_val_slot_data = (double*)__A_11_10_lvl_lvl_val_slot->data;
    size_t __A_11_10_lvl_lvl_val_slot_length = __A_11_10_lvl_lvl_val_slot->length;
    int64_t __A_11_10_lvl_dimension = __A_11_10.lvl->dimension;
    struct CNumpyBuffer* __A_11_10_lvl_ptr_slot = __A_11_10.lvl->ptr;
    int64_t* __A_11_10_lvl_ptr_slot_data = (int64_t*)__A_11_10_lvl_ptr_slot->data;
    size_t __A_11_10_lvl_ptr_slot_length = __A_11_10_lvl_ptr_slot->length;
    struct CNumpyBuffer* __A_11_10_lvl_idx_slot = __A_11_10.lvl->idx;
    int64_t* __A_11_10_lvl_idx_slot_data = (int64_t*)__A_11_10_lvl_idx_slot->data;
    size_t __A_11_10_lvl_idx_slot_length = __A_11_10_lvl_idx_slot->length;
    int64_t __A_11_10_lvl_qos_fill = __A_11_10.lvl->qos_fill;
    int64_t __A_11_10_lvl_qos_stop = __A_11_10.lvl->qos_stop;
    int64_t __A_11_10_lvl_prev_pos = __A_11_10.lvl->prev_pos;
    bool __A_11_10_lvl_frozen = __A_11_10.lvl->frozen;
    int64_t _A_11_dim_0_11 = __A_11_10_lvl_dimension;
    struct C_FiberTensorFType __A_12_13 = _A_12_12;
    struct CNumpyBuffer* __A_12_13_lvl_lvl_val_slot = __A_12_13.lvl->lvl->val;
    double* __A_12_13_lvl_lvl_val_slot_data = (double*)__A_12_13_lvl_lvl_val_slot->data;
    size_t __A_12_13_lvl_lvl_val_slot_length = __A_12_13_lvl_lvl_val_slot->length;
    int64_t __A_12_13_lvl_dimension = __A_12_13.lvl->dimension;
    struct CNumpyBuffer* __A_12_13_lvl_ptr_slot = __A_12_13.lvl->ptr;
    int64_t* __A_12_13_lvl_ptr_slot_data = (int64_t*)__A_12_13_lvl_ptr_slot->data;
    size_t __A_12_13_lvl_ptr_slot_length = __A_12_13_lvl_ptr_slot->length;
    struct CNumpyBuffer* __A_12_13_lvl_idx_slot = __A_12_13.lvl->idx;
    int64_t* __A_12_13_lvl_idx_slot_data = (int64_t*)__A_12_13_lvl_idx_slot->data;
    size_t __A_12_13_lvl_idx_slot_length = __A_12_13_lvl_idx_slot->length;
    int64_t __A_12_13_lvl_qos_fill = __A_12_13.lvl->qos_fill;
    int64_t __A_12_13_lvl_qos_stop = __A_12_13.lvl->qos_stop;
    int64_t __A_12_13_lvl_prev_pos = __A_12_13.lvl->prev_pos;
    bool __A_12_13_lvl_frozen = __A_12_13.lvl->frozen;
    int64_t _A_12_dim_0_14 = __A_12_13_lvl_dimension;
    struct C_BufferizedNDArray* __A_5_16 = _A_5_15;
    struct CNumpyBuffer* __A_5_16_val_slot = __A_5_16->val;
    double* __A_5_16_val_slot_data = (double*)__A_5_16_val_slot->data;
    size_t __A_5_16_val_slot_length = __A_5_16_val_slot->length;
    (void)(((void)0));
    (void)(((void)0));
    __A_5_16_val_slot_data = (double*)__A_5_16_val_slot->resize(&__A_5_16_val_slot->arr, (int64_t)1);
    __A_5_16_val_slot_length = (int64_t)1;
    for (int64_t i = (int64_t)0; i < __A_5_16_val_slot_length; i++) {
        (__A_5_16_val_slot_data)[i] = (double)0.0;
    }
    int64_t q = (__A_11_10_lvl_ptr_slot_data)[(int64_t)0];
    int64_t q_stop = (__A_11_10_lvl_ptr_slot_data)[(int64_t)1];
    int64_t i_stop = (int64_t)1;
    int64_t i_last = (int64_t)0;
    if (q < q_stop) {
        i_stop = (__A_11_10_lvl_idx_slot_data)[q];
        i_last = (__A_11_10_lvl_idx_slot_data)[q_stop - (int64_t)1];
    }
    int64_t q_2 = (__A_12_13_lvl_ptr_slot_data)[(int64_t)0];
    int64_t q_stop_2 = (__A_12_13_lvl_ptr_slot_data)[(int64_t)1];
    int64_t i_stop_2 = (int64_t)1;
    int64_t i_last_2 = (int64_t)0;
    if (q_2 < q_stop_2) {
        i_stop_2 = (__A_12_13_lvl_idx_slot_data)[q_2];
        i_last_2 = (__A_12_13_lvl_idx_slot_data)[q_stop_2 - (int64_t)1];
    }
    if (q < q_stop) {
        if ((__A_11_10_lvl_idx_slot_data)[q] < (int64_t)0) {
            int64_t lo = q;
            int64_t d = (int64_t)1;
            int64_t hi = q + d;
            bool go = hi < q_stop;
            while (go) {
                if ((__A_11_10_lvl_idx_slot_data)[hi] < (int64_t)0) {
                    lo = hi;
                    d = d + d;
                    hi = hi + d;
                    int64_t extremum = (hi < q_stop) ? hi : q_stop;
                    hi = extremum;
                    go = hi < q_stop;
                } else {
                    go = (bool)false;
                }
            }
            int64_t m = (int64_t)1 + lo;
            go = m < hi;
            while (go) {
                m = hi - lo;
                m = m >> (int64_t)1;
                m = lo + m;
                if ((__A_11_10_lvl_idx_slot_data)[m] < (int64_t)0) {
                    lo = m;
                } else {
                    hi = m;
                }
                m = (int64_t)1 + lo;
                go = m < hi;
            }
            q = hi;
        }
    }
    if (q < q_stop) {
        i_stop = (__A_11_10_lvl_idx_slot_data)[q];
    } else {
        i_stop = __A_11_10_lvl_dimension;
    }
    if (q_2 < q_stop_2) {
        if ((__A_12_13_lvl_idx_slot_data)[q_2] < (int64_t)0) {
            int64_t lo_2 = q_2;
            int64_t d_2 = (int64_t)1;
            int64_t hi_2 = q_2 + d_2;
            bool go_2 = hi_2 < q_stop_2;
            while (go_2) {
                if ((__A_12_13_lvl_idx_slot_data)[hi_2] < (int64_t)0) {
                    lo_2 = hi_2;
                    d_2 = d_2 + d_2;
                    hi_2 = hi_2 + d_2;
                    int64_t extremum_2 = (hi_2 < q_stop_2) ? hi_2 : q_stop_2;
                    hi_2 = extremum_2;
                    go_2 = hi_2 < q_stop_2;
                } else {
                    go_2 = (bool)false;
                }
            }
            int64_t m_2 = (int64_t)1 + lo_2;
            go_2 = m_2 < hi_2;
            while (go_2) {
                m_2 = hi_2 - lo_2;
                m_2 = m_2 >> (int64_t)1;
                m_2 = lo_2 + m_2;
                if ((__A_12_13_lvl_idx_slot_data)[m_2] < (int64_t)0) {
                    lo_2 = m_2;
                } else {
                    hi_2 = m_2;
                }
                m_2 = (int64_t)1 + lo_2;
                go_2 = m_2 < hi_2;
            }
            q_2 = hi_2;
        }
    }
    if (q_2 < q_stop_2) {
        i_stop_2 = (__A_12_13_lvl_idx_slot_data)[q_2];
    } else {
        i_stop_2 = __A_12_13_lvl_dimension;
    }
    int64_t i_start = (int64_t)0;
    int64_t extremum_3 = (int64_t)1 + i_last;
    int64_t extremum_4 = (_A_11_dim_0_11 < extremum_3) ? _A_11_dim_0_11 : extremum_3;
    int64_t extremum_5 = (int64_t)1 + i_last_2;
    int64_t extremum_6 = (extremum_4 < extremum_5) ? extremum_4 : extremum_5;
    bool cond = i_start < (extremum_6);
    while (cond) {
        int64_t extremum_8 = (i_stop < i_stop_2) ? i_stop : i_stop_2;
        int64_t extremum_7 = (int64_t)1 + (extremum_8);
        int64_t extremum_9 = (extremum_7 < _A_11_dim_0_11) ? extremum_7 : _A_11_dim_0_11;
        int64_t extremum_10 = (int64_t)1 + i_last;
        int64_t extremum_11 = (extremum_9 < extremum_10) ? extremum_9 : extremum_10;
        int64_t extremum_12 = (int64_t)1 + i_last_2;
        int64_t extremum_13 = (extremum_11 < extremum_12) ? extremum_11 : extremum_12;
        int64_t i_end = extremum_13;
        int64_t _i_4_17__pos = q_2;
        int64_t _i_4_17__pos_2 = q;
        int64_t _i_4_17__pos_3 = q;
        int64_t _i_4_17__pos_4 = q_2;
        int64_t extremum_14 = (i_start > i_stop) ? i_start : i_stop;
        int64_t extremum_15 = (extremum_14 > i_stop_2) ? extremum_14 : i_stop_2;
        for (int64_t _i_4_17 = extremum_15; _i_4_17 < i_end; _i_4_17++) {
            (__A_5_16_val_slot_data)[(int64_t)0] = (__A_5_16_val_slot_data)[(int64_t)0] + ((__A_11_10_lvl_lvl_val_slot_data)[_i_4_17__pos_3] * (__A_12_13_lvl_lvl_val_slot_data)[_i_4_17__pos_4]);
        }
        if (((int64_t)1 + i_stop) == i_end) {
            q = (int64_t)1 + q;
            if (q < q_stop) {
                i_stop = (__A_11_10_lvl_idx_slot_data)[q];
            } else {
                i_stop = __A_11_10_lvl_dimension;
            }
        }
        if (((int64_t)1 + i_stop_2) == i_end) {
            q_2 = (int64_t)1 + q_2;
            if (q_2 < q_stop_2) {
                i_stop_2 = (__A_12_13_lvl_idx_slot_data)[q_2];
            } else {
                i_stop_2 = __A_12_13_lvl_dimension;
            }
        }
        i_start = i_end;
        int64_t extremum_16 = (int64_t)1 + i_last;
        int64_t extremum_17 = (_A_11_dim_0_11 < extremum_16) ? _A_11_dim_0_11 : extremum_16;
        int64_t extremum_18 = (int64_t)1 + i_last_2;
        int64_t extremum_19 = (extremum_17 < extremum_18) ? extremum_17 : extremum_18;
        cond = i_start < (extremum_19);
    }
    __A_11_10_lvl_lvl_val_slot->data = (void*)__A_11_10_lvl_lvl_val_slot_data;
    __A_11_10_lvl_lvl_val_slot->length = __A_11_10_lvl_lvl_val_slot_length;
    __A_11_10_lvl_ptr_slot->data = (void*)__A_11_10_lvl_ptr_slot_data;
    __A_11_10_lvl_ptr_slot->length = __A_11_10_lvl_ptr_slot_length;
    __A_11_10_lvl_idx_slot->data = (void*)__A_11_10_lvl_idx_slot_data;
    __A_11_10_lvl_idx_slot->length = __A_11_10_lvl_idx_slot_length;
    __A_12_13_lvl_lvl_val_slot->data = (void*)__A_12_13_lvl_lvl_val_slot_data;
    __A_12_13_lvl_lvl_val_slot->length = __A_12_13_lvl_lvl_val_slot_length;
    __A_12_13_lvl_ptr_slot->data = (void*)__A_12_13_lvl_ptr_slot_data;
    __A_12_13_lvl_ptr_slot->length = __A_12_13_lvl_ptr_slot_length;
    __A_12_13_lvl_idx_slot->data = (void*)__A_12_13_lvl_idx_slot_data;
    __A_12_13_lvl_idx_slot->length = __A_12_13_lvl_idx_slot_length;
    __A_5_16_val_slot->data = (void*)__A_5_16_val_slot_data;
    __A_5_16_val_slot->length = __A_5_16_val_slot_length;
    struct C_CTuple_2 main_return = (struct C_CTuple_2){.element_0 = _A_5_15};
    return main_return;
}
