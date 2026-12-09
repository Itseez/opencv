__all__ = [
    "apply_manual_api_refinement"
]

from typing import cast, Sequence, Callable, Iterable, Optional

from .nodes import (NamespaceNode, FunctionNode, OptionalTypeNode, TypeNode,
                    ClassProperty, PrimitiveTypeNode, ASTNodeTypeNode,
                    AggregatedTypeNode, CallableTypeNode, AnyTypeNode,
                    TupleTypeNode, UnionTypeNode, ProtocolClassNode,
                    DictTypeNode, ClassTypeNode, AliasRefTypeNode, AliasTypeNode,
                    NDArrayTypeNode, TypeVarTypeNode)
from .ast_utils import (find_function_node, SymbolName,
                        for_each_function_overload, ScopeNotFoundError,
                        SymbolNotFoundError)
from .types_conversion import create_type_node


def apply_manual_api_refinement(root: NamespaceNode) -> None:
    refine_highgui_module(root)
    refine_cuda_module(root)
    export_matrix_type_constants(root)
    refine_dnn_module(root)
    # Export OpenCV exception class
    builtin_exception = root.add_class("Exception")
    builtin_exception.is_exported = False
    root.add_class("error", (builtin_exception, ), ERROR_CLASS_PROPERTIES)
    for symbol_name, refine_symbol in NODES_TO_REFINE.items():
        try:
            refine_symbol(root, symbol_name)
        except (ScopeNotFoundError, SymbolNotFoundError):
            # Function is not part of this build, e.g. its module is disabled
            continue
    version_constant = root.add_constant("__version__", "<unused>")
    version_constant._value_type = "str"

    convert_returned_scalar_to_tuple(root)

    """
    def redirectError(
        onError: Callable[[int, str, str, str, int], None] | None
    ) -> None: ...
    """
    root.add_function("redirectError", [
        FunctionNode.Arg(
            "onError",
            OptionalTypeNode(
                CallableTypeNode(
                    "ErrorCallback",
                    [
                        PrimitiveTypeNode.int_(),
                        PrimitiveTypeNode.str_(),
                        PrimitiveTypeNode.str_(),
                        PrimitiveTypeNode.str_(),
                        PrimitiveTypeNode.int_()
                    ]
                )
            )
        )
    ])

    root.add_function("setUseExactNumpyDtypes", [
        FunctionNode.Arg("flag", PrimitiveTypeNode.bool_())
    ])
    root.add_function("useExactNumpyDtypes",
                      return_type=FunctionNode.RetType(PrimitiveTypeNode.bool_()))


def make_optional_none_return(root_node: NamespaceNode,
                              function_symbol_name: SymbolName) -> None:
    """
    Make return type Optional[MatLike],
    for the functions that may return None.
    """
    function = find_function_node(root_node, function_symbol_name)
    for overload in function.overloads:
        if overload.return_type is not None:
            if not isinstance(overload.return_type.type_node, OptionalTypeNode):
                overload.return_type.type_node = OptionalTypeNode(
                    overload.return_type.type_node
                )

def export_matrix_type_constants(root: NamespaceNode) -> None:
    MAX_PREDEFINED_CHANNELS = 4
    CN_SHIFT = 5

    # Values must match modules/core/include/opencv2/core/hal/interface.h
    depths = (("CV_8U", 0), ("CV_8S", 1), ("CV_16U", 2), ("CV_16S", 3),
              ("CV_32S", 4), ("CV_32F", 5), ("CV_64F", 6), ("CV_16F", 7),
              ("CV_16BF", 8), ("CV_Bool", 9), ("CV_64U", 10), ("CV_64S", 11),
              ("CV_32U", 12), ("CV_8F_E4M3FN", 13), ("CV_8F_E4M3FNUZ", 14))
    for depth_name, depth_value in depths:
        # Export depth constants
        root.add_constant(depth_name, str(depth_value))
        # Export predefined types
        for c in range(MAX_PREDEFINED_CHANNELS):
            root.add_constant(f"{depth_name}C{c + 1}",
                              f"{depth_value + (c << CN_SHIFT)}")
        # Export type creation function
        root.add_function(
            f"{depth_name}C",
            (FunctionNode.Arg("channels", PrimitiveTypeNode.int_()), ),
            FunctionNode.RetType(PrimitiveTypeNode.int_())
        )
    # Export CV_MAKETYPE
    root.add_function(
        "CV_MAKETYPE",
        (FunctionNode.Arg("depth", PrimitiveTypeNode.int_()),
         FunctionNode.Arg("channels", PrimitiveTypeNode.int_())),
        FunctionNode.RetType(PrimitiveTypeNode.int_())
    )


def make_optional_arg(*arg_names: str) -> Callable[[NamespaceNode, SymbolName], None]:
    def _make_optional_arg(root_node: NamespaceNode,
                           function_symbol_name: SymbolName) -> None:
        function = find_function_node(root_node, function_symbol_name)
        for arg_name in arg_names:
            found_overload_with_arg = False

            for overload in function.overloads:
                arg_idx = _find_argument_index(overload.arguments, arg_name)

                # skip overloads without this argument
                if arg_idx is None:
                    continue

                # Avoid multiplying optional qualification
                if isinstance(overload.arguments[arg_idx].type_node, OptionalTypeNode):
                    continue

                overload.arguments[arg_idx].type_node = OptionalTypeNode(
                    cast(TypeNode, overload.arguments[arg_idx].type_node)
                )

                found_overload_with_arg = True

            if not found_overload_with_arg:
                raise RuntimeError(
                    f"Failed to find argument with name: '{arg_name}'"
                    f" in '{function_symbol_name.name}' overloads"
                )

    return _make_optional_arg


def make_dtype_preserving(*arg_names: str) -> Callable[[NamespaceNode, SymbolName], None]:
    """Link dtypes of the listed array arguments and the returned array.

    NumPy overloads of the refined function become generic over the array
    dtype, so a type checker knows that the result has the same dtype as
    the input:

        def erode(src: numpy.ndarray[Any, numpy.dtype[NumPyScalarT]], ...)
            -> numpy.ndarray[Any, numpy.dtype[NumPyScalarT]]: ...

    Only the dtype is generic, because the shape of the output may differ from
    the input one, e.g. (H, W, 1) input is returned as (H, W). Overloads with
    UMat arguments and arguments that are not listed (e.g. `dst`) are kept
    unchanged. The overloads are generated in this order:
    1. the original MatLike overload, restricted to cv2.Mat inputs,
    2. the generic NumPy overload for the dtypes in NumPyScalarT,
    3. a NumPy overload for other integer dtypes (e.g. int64), which returns
       the broad type, because the Python Mat converter can change them,
    4. a fallback with the original MatLike inputs, returning the broad type.
    cv2.Mat is a subclass of numpy.ndarray, so the cv2.Mat overload comes
    first. The NumPy arrays are written as numpy.typing.NDArray[...]; with the
    numpy.ndarray[..., numpy.dtype[...]] spelling mypy returns Any for chained
    calls. This can't be derived from the function signature, so it should
    be applied to functions with the same input and output dtype only.
    """
    def _make_dtype_preserving(root_node: NamespaceNode,
                               function_symbol_name: SymbolName) -> None:
        function = find_function_node(root_node, function_symbol_name)
        dtype_node = TypeVarTypeNode("NumPyScalarT")
        cv_mat_node = ASTNodeTypeNode("Mat", module_name="cv2.mat_wrapper")
        # Integer dtypes that the Python Mat converter does not always keep.
        other_dtype_array_node = NDArrayTypeNode(
            "Mat", dtype="numpy.int64 | numpy.uint32 | numpy.uint64",
            use_ndarray_alias=True
        )
        found_arg_names = set()
        idx = 0
        while idx < len(function.overloads):
            overload = function.overloads[idx]
            idx += 1
            arg_indices = [_find_argument_index(overload.arguments, name)
                           for name in arg_names]
            found_arg_names.update(name for name, i in zip(arg_names, arg_indices)
                                   if i is not None)
            if overload.return_type is None \
                    or not _is_matlike(overload.return_type.type_node):
                continue
            if None in arg_indices:
                continue
            refined_indices = []
            for i in cast(Sequence[int], arg_indices):
                # UMat overloads and arguments of other types are not refined
                if not _is_matlike(overload.arguments[i].type_node):
                    break
                refined_indices.append(i)
            else:
                array_node = NDArrayTypeNode("Mat", dtype=dtype_node,
                                             use_ndarray_alias=True)
                original_types = {i: overload.arguments[i].type_node
                                  for i in refined_indices}
                arguments = list(overload.arguments)
                for i in refined_indices:
                    arguments[i] = FunctionNode.Arg(
                        overload.arguments[i].name, array_node,
                        overload.arguments[i].default_value
                    )
                # Put the generic NumPy overload after the original MatLike one
                # and restrict the original one to cv2.Mat inputs. cv2.Mat is a
                # subclass of numpy.ndarray, so the cv2.Mat overload has to come
                # first to be matched for cv2.Mat inputs.
                for i in refined_indices:
                    overload.arguments[i] = FunctionNode.Arg(
                        overload.arguments[i].name, cv_mat_node,
                        overload.arguments[i].default_value
                    )
                function.overloads.insert(idx, FunctionNode.Overload(
                    arguments, FunctionNode.RetType(array_node)
                ))
                idx += 1

                # Arrays with other integer dtypes (e.g. int64) get the broad
                # return type, because the converter can change their dtype.
                # These dtypes are disjoint from the NumPyScalarT constraints,
                # so this overload does not overlap the generic one.
                other_arguments = list(overload.arguments)
                for i in refined_indices:
                    other_arguments[i] = FunctionNode.Arg(
                        overload.arguments[i].name, other_dtype_array_node,
                        overload.arguments[i].default_value
                    )
                function.overloads.insert(idx, FunctionNode.Overload(
                    other_arguments, overload.return_type
                ))
                idx += 1

                # Last fallback with MatLike inputs (e.g. results of functions
                # that are not refined), returning the broad type.
                fallback_arguments = list(overload.arguments)
                for i in refined_indices:
                    fallback_arguments[i] = FunctionNode.Arg(
                        overload.arguments[i].name, original_types[i],
                        overload.arguments[i].default_value
                    )
                function.overloads.insert(idx, FunctionNode.Overload(
                    fallback_arguments, overload.return_type
                ))
                idx += 1

        for name in arg_names:
            if name not in found_arg_names:
                raise RuntimeError(
                    f"Failed to find argument with name: '{name}'"
                    f" in '{function_symbol_name.name}' overloads"
                )

    return _make_dtype_preserving


def convert_returned_scalar_to_tuple(root: NamespaceNode) -> None:
    """Force `tuple[float, float, float, float]` usage instead of Scalar alias
    for return types due to `pyopencv_from` specialization for Scalar type.
    """

    float_4_tuple_node = TupleTypeNode(
        "ScalarOutput",
        items=(PrimitiveTypeNode.float_(),) * 4
    )

    def fix_scalar_return_type(fn: FunctionNode.Overload):
        if fn.return_type is None:
            return
        if fn.return_type.type_node.typename == "Scalar":
            fn.return_type.type_node = float_4_tuple_node

    for overload in for_each_function_overload(root):
        fix_scalar_return_type(overload)

    for ns in root.namespaces.values():
        for overload in for_each_function_overload(ns):
            fix_scalar_return_type(overload)


def refine_cuda_module(root: NamespaceNode) -> None:
    def fix_cudaoptflow_enums_names() -> None:
        for class_name in ("NvidiaOpticalFlow_1_0", "NvidiaOpticalFlow_2_0"):
            if class_name not in cuda_root.classes:
                continue
            opt_flow_class = cuda_root.classes[class_name]
            _trim_class_name_from_argument_types(
                for_each_function_overload(opt_flow_class), class_name
            )

    def fix_namespace_usage_scope(cuda_ns: NamespaceNode) -> None:
        USED_TYPES = ("GpuMat", "Stream")

        def fix_type_usage(type_node: TypeNode) -> None:
            if isinstance(type_node, AggregatedTypeNode):
                for item in type_node.items:
                    fix_type_usage(item)
            if isinstance(type_node, ASTNodeTypeNode):
                if type_node._typename in USED_TYPES:
                    type_node._typename = f"cuda_{type_node._typename}"

        for overload in for_each_function_overload(cuda_ns):
            if overload.return_type is not None:
                fix_type_usage(overload.return_type.type_node)
            for type_node in [arg.type_node for arg in overload.arguments
                              if arg.type_node is not None]:
                fix_type_usage(type_node)

    if "cuda" not in root.namespaces:
        return
    cuda_root = root.namespaces["cuda"]
    fix_cudaoptflow_enums_names()
    for ns in [ns for ns_name, ns in root.namespaces.items()
               if ns_name.startswith("cuda")]:
        fix_namespace_usage_scope(ns)


def refine_highgui_module(root: NamespaceNode) -> None:
    # Check if library is built with enabled highgui module
    if "destroyAllWindows" not in root.functions:
        return
    """
    def createTrackbar(trackbarName: str,
                       windowName: str,
                       value: int,
                       count: int,
                       onChange: Callable[[int], None]) -> None: ...
    """
    root.add_function(
        "createTrackbar",
        [
            FunctionNode.Arg("trackbarName", PrimitiveTypeNode.str_()),
            FunctionNode.Arg("windowName", PrimitiveTypeNode.str_()),
            FunctionNode.Arg("value", PrimitiveTypeNode.int_()),
            FunctionNode.Arg("count", PrimitiveTypeNode.int_()),
            FunctionNode.Arg("onChange",
                             CallableTypeNode("TrackbarCallback",
                                              PrimitiveTypeNode.int_("int"))),
        ]
    )
    """
    def createButton(buttonName: str,
                     onChange: Callable[[tuple[int] | tuple[int, Any]], None],
                     userData: Any | None = ...,
                     buttonType: int = ...,
                     initialButtonState: int = ...) -> None: ...
    """
    root.add_function(
        "createButton",
        [
            FunctionNode.Arg("buttonName", PrimitiveTypeNode.str_()),
            FunctionNode.Arg(
                "onChange",
                CallableTypeNode(
                    "ButtonCallback",
                    UnionTypeNode(
                        "onButtonChangeCallbackData",
                        [
                            TupleTypeNode("onButtonChangeCallbackData",
                                          [PrimitiveTypeNode.int_(), ]),
                            TupleTypeNode("onButtonChangeCallbackData",
                                          [PrimitiveTypeNode.int_(),
                                           AnyTypeNode("void*")])
                        ]
                    )
                )),
            FunctionNode.Arg("userData",
                             OptionalTypeNode(AnyTypeNode("void*")),
                             default_value="None"),
            FunctionNode.Arg("buttonType", PrimitiveTypeNode.int_(),
                             default_value="0"),
            FunctionNode.Arg("initialButtonState", PrimitiveTypeNode.int_(),
                             default_value="0")
        ]
    )
    """
    def setMouseCallback(
        window_name: str,
        on_mouse: Callback[[int, int, int, int, Any | None], None],
        param: Any | None = ...
    ) -> None: ...
    """
    root.add_function(
        "setMouseCallback",
        [
            FunctionNode.Arg("window_name", PrimitiveTypeNode.str_()),
            FunctionNode.Arg(
                "on_mouse",
                CallableTypeNode("MouseCallback", [
                    PrimitiveTypeNode.int_(),
                    PrimitiveTypeNode.int_(),
                    PrimitiveTypeNode.int_(),
                    PrimitiveTypeNode.int_(),
                    OptionalTypeNode(AnyTypeNode("void*"))
                ])
            ),
            FunctionNode.Arg("param", OptionalTypeNode(AnyTypeNode("void*")),
                             default_value="None")
        ]
    )


def refine_dnn_module(root: NamespaceNode) -> None:
    if "dnn" not in root.namespaces:
        return
    dnn_module = root.namespaces["dnn"]

    """
    class LayerProtocol(Protocol):
        def __init__(
            self, params: dict[str, DictValue],
            blobs: typing.Sequence[cv2.typing.MatLike]
        ) -> None: ...

        def getMemoryShapes(
            self, inputs: typing.Sequence[typing.Sequence[int]]
        ) -> typing.Sequence[typing.Sequence[int]]: ...

        def forward(
            self, inputs: typing.Sequence[cv2.typing.MatLike]
        ) -> typing.Sequence[cv2.typing.MatLike]: ...
    """
    layer_proto = ProtocolClassNode("LayerProtocol", dnn_module)
    layer_proto.add_function(
        "__init__",
        arguments=[
            FunctionNode.Arg(
                "params",
                DictTypeNode(
                    "LayerParams", PrimitiveTypeNode.str_(),
                    create_type_node("cv::dnn::DictValue")
                )
            ),
            FunctionNode.Arg("blobs", create_type_node("vector<cv::Mat>"))
        ]
    )
    layer_proto.add_function(
        "getMemoryShapes",
        arguments=[
            FunctionNode.Arg("inputs",
                             create_type_node("vector<vector<int>>"))
        ],
        return_type=FunctionNode.RetType(
            create_type_node("vector<vector<int>>")
        )
    )
    layer_proto.add_function(
        "forward",
        arguments=[
            FunctionNode.Arg("inputs", create_type_node("vector<cv::Mat>"))
        ],
        return_type=FunctionNode.RetType(create_type_node("vector<cv::Mat>"))
    )

    """
    def dnn_registerLayer(layerTypeName: str,
                          layerClass: typing.Type[LayerProtocol]) -> None: ...
    """
    root.add_function(
        "dnn_registerLayer",
        arguments=[
            FunctionNode.Arg("layerTypeName", PrimitiveTypeNode.str_()),
            FunctionNode.Arg(
                "layerClass",
                ClassTypeNode(ASTNodeTypeNode(
                    layer_proto.export_name, f"dnn.{layer_proto.export_name}"
                ))
            )
        ]
    )

    """
    def dnn_unregisterLayer(layerTypeName: str) -> None: ...
    """
    root.add_function(
        "dnn_unregisterLayer",
        arguments=[
            FunctionNode.Arg("layerTypeName", PrimitiveTypeNode.str_())
        ]
    )


def _trim_class_name_from_argument_types(
    overloads: Iterable[FunctionNode.Overload],
    class_name: str
) -> None:
    separator = f"{class_name}_"
    for overload in overloads:
        for arg in [arg for arg in overload.arguments
                    if arg.type_node is not None]:
            ast_node = cast(ASTNodeTypeNode, arg.type_node)
            if class_name in ast_node.ctype_name:
                fixed_name = ast_node._typename.split(separator)[-1]
                ast_node._typename = fixed_name


def _is_matlike(type_node: Optional[TypeNode]) -> bool:
    return isinstance(type_node, AliasTypeNode) \
        and type_node.typename == "MatLike"


def _find_argument_index(arguments: Sequence[FunctionNode.Arg],
                         name: str) -> Optional[int]:
    for i, arg in enumerate(arguments):
        if arg.name == name:
            return i
    return None


def make_matlike_or_scalar_arg(*arg_names: str) -> Callable[[NamespaceNode, SymbolName], None]:
    """Make arguments accept both MatLike and Scalar types.

    This is used for functions like inRange where the C++ InputArray parameter
    can accept both Mat objects and Scalar values (tuples, floats, etc.).

    Example: cv2.inRange(img, (0, 0, 0), (255, 255, 255)) should be valid.
    """
    def _make_matlike_or_scalar_arg(root_node: NamespaceNode,
                                     function_symbol_name: SymbolName) -> None:
        from .predefined_types import PREDEFINED_TYPES

        function = find_function_node(root_node, function_symbol_name)
        for arg_name in arg_names:
            found_overload_with_arg = False

            for overload in function.overloads:
                arg_idx = _find_argument_index(overload.arguments, arg_name)

                # skip overloads without this argument
                if arg_idx is None:
                    continue

                current_type = overload.arguments[arg_idx].type_node

                # Check if it's already a union or if it already includes Scalar
                if isinstance(current_type, UnionTypeNode):
                    # Check if Scalar is already in the union
                    has_scalar = any(
                        isinstance(item, AliasRefTypeNode) and item.typename == "Scalar"
                        for item in current_type.items
                    )
                    if has_scalar:
                        continue
                    # Add Scalar to existing union
                    scalar_ref = AliasRefTypeNode("Scalar")
                    current_type.items = current_type.items + (scalar_ref,)
                else:
                    # Create a union of current type and Scalar
                    scalar_ref = AliasRefTypeNode("Scalar")
                    overload.arguments[arg_idx].type_node = UnionTypeNode(
                        f"{arg_name}_type",
                        (cast(TypeNode, current_type), scalar_ref)
                    )

                found_overload_with_arg = True

            if not found_overload_with_arg:
                raise RuntimeError(
                    f"Failed to find argument with name: '{arg_name}'"
                    f" in '{function_symbol_name.name}' overloads"
                )

    return _make_matlike_or_scalar_arg


def refine_min_max(root_node: NamespaceNode,
                   function_symbol_name: SymbolName) -> None:
    make_matlike_or_scalar_arg("src2")(root_node, function_symbol_name)
    function = find_function_node(root_node, function_symbol_name)
    for overload in tuple(function.overloads):
        first_type = cast(TypeNode, overload.arguments[0].type_node)
        if first_type.typename == "UMat":
            # Keep Scalar/Scalar on Mat without overlapping UMat signatures.
            function.add_overload([
                FunctionNode.Arg("src1", AliasRefTypeNode("Scalar")),
                FunctionNode.Arg("src2", first_type),
                *overload.arguments[2:],
            ], overload.return_type)
        else:
            overload.arguments[0].type_node = UnionTypeNode(
                "src1_type", (first_type, AliasRefTypeNode("Scalar"))
            )

def refine_umat_constructor(root_node: NamespaceNode,
                            function_symbol_name: SymbolName) -> None:
    # shadow_umat.hpp maps Mat inputs even though C++ constructors declare UMat.
    constructor = find_function_node(root_node, function_symbol_name)
    for overload in constructor.overloads:
        index = _find_argument_index(overload.arguments, "m")
        if index is not None:
            argument = overload.arguments[index]
            argument.type_node = UnionTypeNode(
                "umat_input", (cast(TypeNode, argument.type_node), AliasRefTypeNode("MatLike"))
            )


# Functions that return an array with the same dtype as the input one(s).
# Functions with `ddepth`, `dtype` or similar arguments are not listed here,
# because the output dtype depends on the value of the argument.
DTYPE_PRESERVING_FUNCTIONS = {
    # Filtering and morphology
    "erode": ("src", ),
    "dilate": ("src", ),
    "morphologyEx": ("src", ),
    "medianBlur": ("src", ),
    "GaussianBlur": ("src", ),
    "bilateralFilter": ("src", ),
    # Per-element logical operations
    "bitwise_not": ("src", ),
    "bitwise_and": ("src1", "src2"),
    "bitwise_or": ("src1", "src2"),
    "bitwise_xor": ("src1", "src2"),
    # Colorspace conversion and contours
    "cvtColor": ("src", ),
    "approxPolyDP": ("curve", ),
    # Drawing functions modify the input image in place and return it
    "line": ("img", ),
    "arrowedLine": ("img", ),
    "rectangle": ("img", ),
    "circle": ("img", ),
    "ellipse": ("img", ),
    "polylines": ("img", ),
    "fillPoly": ("img", ),
    "fillConvexPoly": ("img", ),
    "drawContours": ("image", ),
    "drawMarker": ("img", ),
    "putText": ("img", ),
}

NODES_TO_REFINE = {
    SymbolName(("cv", ), (), "min"): refine_min_max,
    SymbolName(("cv", ), (), "max"): refine_min_max,
    SymbolName(("cv", ), ("UMat", ), "UMat"): refine_umat_constructor,
    SymbolName(("cv", ), (), "add"): make_matlike_or_scalar_arg("src2"),
    SymbolName(("cv", ), (), "multiply"): make_matlike_or_scalar_arg("src2"),
    SymbolName(("cv", ), (), "remap"): make_optional_arg("map2"),
    SymbolName(("cv", ), (), "resize"): make_optional_arg("dsize"),
    SymbolName(("cv", ), (), "calcHist"): make_optional_arg("mask"),
    SymbolName(("cv", ), (), "floodFill"): make_optional_arg("mask"),
    SymbolName(("cv", ), ("Feature2D", ), "detectAndCompute"): make_optional_arg("mask"),
    SymbolName(("cv", ), (), "findEssentialMat"): make_optional_arg(
        "distCoeffs1", "distCoeffs2", "dist_coeff1", "dist_coeff2"
    ),
    SymbolName(("cv", ), (), "drawFrameAxes"): make_optional_arg("distCoeffs"),
    SymbolName(("cv", ), (), "getOptimalNewCameraMatrix"): make_optional_arg("distCoeffs"),
    SymbolName(("cv", ), (), "initInverseRectificationMap"): make_optional_arg("distCoeffs", "R"),
    SymbolName(("cv", ), (), "initUndistortRectifyMap"): make_optional_arg("distCoeffs", "R"),
    SymbolName(("cv", ), (), "projectPoints"): make_optional_arg("distCoeffs"),
    SymbolName(("cv", ), (), "solveP3P"): make_optional_arg("distCoeffs"),
    SymbolName(("cv", ), (), "solvePnP"): make_optional_arg("distCoeffs"),
    SymbolName(("cv", ), (), "solvePnPGeneric"): make_optional_arg("distCoeffs"),
    SymbolName(("cv", ), (), "solvePnPRansac"): make_optional_arg("distCoeffs"),
    SymbolName(("cv", ), (), "solvePnPRefineLM"): make_optional_arg("distCoeffs"),
    SymbolName(("cv", ), (), "solvePnPRefineVVS"): make_optional_arg("distCoeffs"),
    SymbolName(("cv", ), (), "undistort"): make_optional_arg("distCoeffs"),
    SymbolName(("cv", ), (), "undistortPoints"): make_optional_arg("distCoeffs"),
    SymbolName(("cv", ), (), "calibrateCamera"): make_optional_arg("cameraMatrix", "distCoeffs"),
    SymbolName(("cv", "fisheye"), (), "initUndistortRectifyMap"): make_optional_arg("D"),
    SymbolName(("cv", ), (), "calcOpticalFlowPyrLK"): make_optional_arg("nextPts"),
    SymbolName(("cv", ), (), "calcOpticalFlowFarneback"): make_optional_arg("flow"),
    SymbolName(("cv", ), (), "normalize"): make_optional_arg("dst"),
    SymbolName(("cv", ), (), "kmeans"): make_optional_arg("bestLabels"),
    SymbolName(("cv", ), (), "drawKeypoints"): make_optional_arg("outImage"),
    SymbolName(("cv", ), (), "drawMatches"): make_optional_arg("outImg"),
    SymbolName(("cv", ), (), "drawMatchesKnn"): make_optional_arg("outImg"),
    SymbolName(("cv", ), (), "imread"): make_optional_none_return,
    SymbolName(("cv", ), (), "imdecode"): make_optional_none_return,
    SymbolName(("cv", ), (), "HoughCircles"): make_optional_none_return,
    SymbolName(("cv", ), (), "HoughLines"): make_optional_none_return,
    SymbolName(("cv", ), (), "HoughLinesP"): make_optional_none_return,
    # Fix for issue #28534: inRange should accept Scalar for lowerb and upperb
    SymbolName(("cv", ), (), "inRange"): make_matlike_or_scalar_arg("lowerb", "upperb"),
}

NODES_TO_REFINE.update({
    SymbolName(("cv", ), (), name): make_dtype_preserving(*arg_names)
    for name, arg_names in DTYPE_PRESERVING_FUNCTIONS.items()
})

ERROR_CLASS_PROPERTIES = (
    ClassProperty("code", PrimitiveTypeNode.int_(), False),
    ClassProperty("err", PrimitiveTypeNode.str_(), False),
    ClassProperty("file", PrimitiveTypeNode.str_(), False),
    ClassProperty("func", PrimitiveTypeNode.str_(), False),
    ClassProperty("line", PrimitiveTypeNode.int_(), False),
    ClassProperty("msg", PrimitiveTypeNode.str_(), False),
)
