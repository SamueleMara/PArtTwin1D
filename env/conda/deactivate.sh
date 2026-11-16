# parttwin1d conda deactivation hook — restores what activate.sh changed.
_parttwin_restore() {  # $1 = variable name
    eval "_pt_old=\${_PARTTWIN_OLD_$1-__missing__}"
    if [ "$_pt_old" = "__missing__" ]; then
        return
    elif [ "$_pt_old" = "__unset__" ]; then
        unset "$1"
    else
        export "$1=$_pt_old"
    fi
    unset "_PARTTWIN_OLD_$1"
}
for _pt_var in CUDA_HOME CUDACXX CPATH TORCH_CUDA_ARCH_LIST PYTHONPATH; do
    _parttwin_restore "$_pt_var"
done
unset _pt_var _pt_old PARTTWIN_ENV_HOOK
unset -f _parttwin_restore
