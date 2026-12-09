package org.opencv.core;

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

    // Volatile sink prevents JIT/ART from shortening ref's live range across a native call
    // on Java 8 / Android without reflection or per-call allocation overhead.
    private static volatile Object reachabilitySink;

    public static void reachabilityFence(Object ref) {
        if (ref == null) {
            return;
        }
        reachabilitySink = ref;
        if (reachabilitySink == ref) {
            reachabilitySink = null;
        }
    }

    private static native void n_delete(long nativeObj);

    public final long nativeObj;
}
