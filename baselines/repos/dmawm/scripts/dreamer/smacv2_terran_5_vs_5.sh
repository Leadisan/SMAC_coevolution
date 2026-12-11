for seed in 0 1 2 3 4; do
    CUDA_VISIBLE_DEVICES=0 python main.py \
        --name train \
        --trainer dreamer \
        --env smacv2 \
        --env_args.map_name terran_5_vs_5 \
        --env_args.use_absorbing_state True \
        --env_args.trailing_absorbing_state_length 2 \
        --train.num_env_steps 1005000 \
        --train.imagination_steps 4 \
        --use_eval True \
        --replay.capacity 250000 \
        --critic.use_critic_transformer True \
        --train.share_critics True \
        --train.share_actors True \
        --seed $seed
    sleep 2
done
