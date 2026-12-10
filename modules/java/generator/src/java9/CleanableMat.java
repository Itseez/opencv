package org.opencv.core;

import java.lang.ref.Cleaner;
import java.lang.ref.Reference;

public abstract class CleanableMat {
    // A native memory cleaner for the OpenCV library
    public static Cleaner cleaner = Cleaner.create();

    protected CleanableMat(long obj) {
        if (obj == 0)
            throw new UnsupportedOperationException("Native object address is NULL");

        nativeObj = obj;

        // The n_delete action must not refer to the object being registered. So, do not use nativeObj directly.
        long nativeObjCopy = nativeObj;
        cleaner.register(this, () -> n_delete(nativeObjCopy));
    }

    protected static void reachabilityFence(Object ref) {
        Reference.reachabilityFence(ref);
    }

    private static native void n_delete(long nativeObj);

    public final long nativeObj;
}
