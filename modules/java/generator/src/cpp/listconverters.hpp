// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html

// Author: abratchik

#ifndef LISTCONVERTERS_HPP
#define	LISTCONVERTERS_HPP

#include "opencv2/opencv_modules.hpp"
#include "opencv2/core.hpp"

jobject vector_String_to_List(JNIEnv* env, std::vector<cv::String>& vs);

std::vector<cv::String> List_to_vector_String(JNIEnv* env, jobject list);

void Copy_vector_String_to_List(JNIEnv* env, std::vector<cv::String>& vs, jobject list);


jobject vector_string_to_List(JNIEnv* env, std::vector<std::string>& vs);

std::vector<std::string> List_to_vector_string(JNIEnv* env, jobject list);

void Copy_vector_string_to_List(JNIEnv* env, std::vector<std::string>& vs, jobject list);

// Generic converters between std::vector<T> and java.util.List for classes wrapped by value
// (CV_EXPORTS_W_SIMPLE: the Java object owns a T*). The generator emits named wrappers
// (vector_<T>_to_List, List_to_vector_<T>, Copy_vector_<T>_to_List) on top of these.
// They rely on the macros of opencv_java.hpp and the converters of converters.h (see common.h).

template<typename T>
jobject vector_wrapped_to_List(JNIEnv* env, const std::vector<T>& vs, const char* jclassName)
{
    static jclass juArrayList = ARRAYLIST(env);
    static jmethodID m_create = CONSTRUCTOR(env, juArrayList);
    jmethodID m_add = LIST_ADD(env, juArrayList);
    jclass jItemClass = env->FindClass(jclassName);
    const std::string signature = std::string("(J)L") + jclassName + ";";
    jmethodID m_fromPtr = env->GetStaticMethodID(jItemClass, "__fromPtr__", signature.c_str());

    jobject result = env->NewObject(juArrayList, m_create, (jint)vs.size());
    for (size_t i = 0; i < vs.size(); i++)
    {
        jobject element = env->CallStaticObjectMethod(jItemClass, m_fromPtr, (jlong)(new T(vs[i])));
        env->CallBooleanMethod(result, m_add, element);
        env->DeleteLocalRef(element);
    }
    env->DeleteLocalRef(jItemClass);
    return result;
}

template<typename T>
std::vector<T> List_to_vector_wrapped(JNIEnv* env, jobject list, const char* jclassName)
{
    std::vector<T> result;
    if (!list)
        return result;
    jclass juList = env->FindClass("java/util/List");
    jmethodID m_size = LIST_SIZE(env, juList);
    jmethodID m_get = LIST_GET(env, juList);
    jclass jItemClass = env->FindClass(jclassName);
    jmethodID m_addr = env->GetMethodID(jItemClass, "getNativeObjAddr", "()J");
    jint len = env->CallIntMethod(list, m_size);
    result.reserve(len);
    for (jint i = 0; i < len; i++)
    {
        jobject element = env->CallObjectMethod(list, m_get, i);
        if (!element || !env->IsInstanceOf(element, jItemClass))
        {
            if (element)
                env->DeleteLocalRef(element);
            env->DeleteLocalRef(jItemClass);
            env->DeleteLocalRef(juList);
            CV_Error(cv::Error::StsBadArg, "List element is null or not an instance of expected class");
        }
        jlong addr = env->CallLongMethod(element, m_addr);
        env->DeleteLocalRef(element);
        if (!addr)
        {
            env->DeleteLocalRef(jItemClass);
            env->DeleteLocalRef(juList);
            CV_Error(cv::Error::StsBadArg, "List element has null native address");
        }
        result.push_back(*(T*)addr);
    }
    env->DeleteLocalRef(jItemClass);
    env->DeleteLocalRef(juList);
    return result;
}

template<typename T>
void Copy_vector_wrapped_to_List(JNIEnv* env, const std::vector<T>& vs, jobject list, const char* jclassName)
{
    if (!list)
        return;
    jclass juList = env->FindClass("java/util/List");
    jmethodID m_clear = LIST_CLEAR(env, juList);
    jmethodID m_addAll = env->GetMethodID(juList, "addAll", "(Ljava/util/Collection;)Z");
    env->CallVoidMethod(list, m_clear);
    jobject items = vector_wrapped_to_List(env, vs, jclassName);
    env->CallBooleanMethod(list, m_addAll, items);
    env->DeleteLocalRef(items);
    env->DeleteLocalRef(juList);
}

// std::vector<enum> is passed to Java as MatOfInt
template<typename E>
void Mat_to_vector_enum(cv::Mat& mat, std::vector<E>& v)
{
    std::vector<int> vi;
    Mat_to_vector_int(mat, vi);
    v.resize(vi.size());
    for (size_t i = 0; i < vi.size(); i++)
        v[i] = static_cast<E>(vi[i]);
}

template<typename E>
void vector_enum_to_Mat(std::vector<E>& v, cv::Mat& mat)
{
    std::vector<int> vi(v.size());
    for (size_t i = 0; i < v.size(); i++)
        vi[i] = static_cast<int>(v[i]);
    vector_int_to_Mat(vi, mat);
}

#ifdef HAVE_OPENCV_DNN
#include "opencv2/dnn.hpp"

void Copy_vector_MatShape_to_List(JNIEnv* env, std::vector<cv::MatShape>& vs, jobject list);

#endif // HAVE_OPENCV_DNN

#endif /* LISTCONVERTERS_HPP */
