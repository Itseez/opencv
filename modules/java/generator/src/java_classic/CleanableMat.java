package org.opencv.core;

import java.lang.ref.Reference;
import java.lang.reflect.Method;

public abstract class CleanableMat {

    protected CleanableMat(long obj) {
        if (obj == 0)
            throw new UnsupportedOperationException("Native object address is NULL");

        nativeObj = obj;
    }

    @Override
    protected void finalize() throws Throwable {
        n_delete(nativeObj);
        super.finalize();
    }

    private static final Method REACHABILITY_FENCE_METHOD = findReachabilityFenceMethod();
    private static volatile Object reachabilitySink;

    private static Method findReachabilityFenceMethod() {
        try {
            return Reference.class.getMethod("reachabilityFence", Object.class);
        } catch (NoSuchMethodException e) {
            return null;
        }
    }

    public static void reachabilityFence(Object ref) {
        if (ref == null) {
            return;
        }
        if (REACHABILITY_FENCE_METHOD != null) {
            try {
                REACHABILITY_FENCE_METHOD.invoke(null, ref);
                return;
            } catch (ReflectiveOperationException e) {
                // Fall through to volatile sink.
            }
        }
        reachabilitySink = ref;
        if (reachabilitySink == ref) {
            reachabilitySink = null;
        }
    }

    private static native void n_delete(long nativeObj);

    public final long nativeObj;
}
