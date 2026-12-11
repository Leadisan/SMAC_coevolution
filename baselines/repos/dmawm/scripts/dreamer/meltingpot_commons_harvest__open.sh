for seed in 0 1 2 3 4; do
    CUDA_VISIBLE_DEVICES=0 python main.py \
        --name train \
        --trainer dreamer \
        --env meltingpot \
        --env_args.substrate commons_harvest__open \
        --env_args.roles default default default default default default default \
        --train.num_env_steps 405000 \
        --train.imagination_steps 4 \
        --use_eval True \
        --replay.capacity 250000 \
        --replay.offload False \
        --critic.use_critic_transformer True \
        --train.share_critics True \
        --train.share_actors True \
        --seed $seed
    sleep 2
done
