# Source in the A5 decode container after loading CANN.
export MEGA_KDA_PACKAGE_DIR="/mnt/share/z00955625/mega-kda-mx/20261124-dbd51b5a"
mega_vendor="$MEGA_KDA_PACKAGE_DIR/fla_npu/opp/vendors/fla_npu_transformer"
test -f "$MEGA_KDA_PACKAGE_DIR/fla_npu/libfla_npu_stable.so" && test -f "$mega_vendor/op_api/lib/libcust_opapi.so" || return 1
case "${ASCEND_CUSTOM_OPP_PATH:-}" in
    "$mega_vendor"|"$mega_vendor":*) ;;
    *) export ASCEND_CUSTOM_OPP_PATH="$mega_vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}" ;;
esac
unset mega_vendor
