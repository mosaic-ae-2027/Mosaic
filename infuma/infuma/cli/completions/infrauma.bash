#!/bin/bash
# Bash completion script for infuma CLI
# Source this file in your .bashrc: source /path/to/infuma.bash

_infrauma_completion() {
    local cur prev opts
    COMPREPLY=()
    cur="${COMP_WORDS[COMP_CWORD]}"
    prev="${COMP_WORDS[COMP_CWORD-1]}"

    # Main commands
    local commands="component memory policy daemon faiss kvcached serving runtime-scaling help"

    # Component subcommands
    local component_cmds="register list status unregister"

    # Memory subcommands
    local memory_cmds="stats alloc rebalance"

    # Policy subcommands
    local policy_cmds="violations audit"

    # Daemon subcommands
    local daemon_cmds="start stop status"

    # Faiss subcommands
    local faiss_cmds="pool-list"

    # KVCached subcommands
    local kvcached_cmds="resize"

    # Runtime scaling subcommands
    local runtime_scaling_cmds="status"

    case ${COMP_CWORD} in
        1)
            COMPREPLY=( $(compgen -W "${commands}" -- ${cur}) )
            return 0
            ;;
        2)
            case ${prev} in
                component|c)
                    COMPREPLY=( $(compgen -W "${component_cmds}" -- ${cur}) )
                    return 0
                    ;;
                memory|m)
                    COMPREPLY=( $(compgen -W "${memory_cmds}" -- ${cur}) )
                    return 0
                    ;;
                policy|p)
                    COMPREPLY=( $(compgen -W "${policy_cmds}" -- ${cur}) )
                    return 0
                    ;;
                daemon|d)
                    COMPREPLY=( $(compgen -W "${daemon_cmds}" -- ${cur}) )
                    return 0
                    ;;
                faiss|f)
                    COMPREPLY=( $(compgen -W "${faiss_cmds}" -- ${cur}) )
                    return 0
                    ;;
                kvcached|kv)
                    COMPREPLY=( $(compgen -W "${kvcached_cmds}" -- ${cur}) )
                    return 0
                    ;;
                runtime-scaling|rs)
                    COMPREPLY=( $(compgen -W "${runtime_scaling_cmds}" -- ${cur}) )
                    return 0
                    ;;
            esac
            ;;
    esac
}

complete -F _infrauma_completion infuma
