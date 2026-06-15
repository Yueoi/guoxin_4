# 小组 Git 使用教程

适用对象：第一次使用 Git 的组员

目标：学会安装 Git、获取项目、在自己的分支开发、提交代码、推送到 GitHub，并知道遇到常见问题时该怎么处理。

## 1. Git 是干什么的

Git 用来管理代码版本，GitHub 用来保存远程仓库并方便多人协作。

在小组开发中，Git 的作用主要有：

- 记录每次代码修改
- 避免多人互相覆盖代码
- 方便把每个人的代码合并到一起
- 出问题时方便查看和回退历史

## 2. 先安装 Git

### 2.1 下载 Git

打开官网下载安装包：

[Git 官网](https://git-scm.com/downloads)

Windows 用户一般下载 64-bit 版本即可。

### 2.2 安装 Git

安装时大部分选项保持默认即可，一路点击 `Next` 即可。

建议注意这两点：

- 编辑器可以选 `Visual Studio Code`，如果你平时用 VS Code
- 命令行环境建议保持默认

安装完成后，打开 `Git Bash`，输入：

```bash
git --version
```

如果看到类似下面的输出，就说明安装成功：

```bash
git version 2.xx.x
```

## 3. 第一次配置 Git

第一次安装完成后，需要告诉 Git 你是谁。

在 `Git Bash` 里输入：

```bash
git config --global user.name "你的名字"
git config --global user.email "你的GitHub邮箱"
```

例如：

```bash
git config --global user.name "zhangsan"
git config --global user.email "123456789@qq.com"
```

检查是否配置成功：

```bash
git config --global --list
```

## 4. 获取项目代码

如果你本地还没有项目，先把 GitHub 上的仓库下载到电脑。

```bash
git clone 仓库地址
```

例如：

```bash
git clone https://github.com/xxx/xxx.git
```

进入项目目录：

```bash
cd 项目文件夹名
```

如果你已经有这个项目文件夹了，并且已经是组长发给你的 Git 工程，就不用重复 `clone`。

## 5. 我们小组的协作规则

为了避免代码混乱，统一按下面规则开发：

1. 不要直接在 `main` 分支上写代码
2. 每个人都在自己的分支上开发
3. 开始写代码前先同步最新代码
4. 每次写完后及时提交
5. 提交完成后推送到 GitHub
6. 由组长负责把代码合并到 `main`

## 6. 什么是分支

你可以把分支理解成“自己的开发副本”。

- `main`：主分支，保存当前稳定版本
- `feature-xxx`：个人功能分支，用来写自己的代码

每个组员都应该在自己的分支开发，不要直接改 `main`。

## 7. 日常开发标准流程

下面这套流程，是每次开发前后都要走的。

### 7.1 先进入项目目录

```bash
cd 项目文件夹名
```

### 7.2 查看当前状态

```bash
git status
```

这个命令用来查看：

- 当前在哪个分支
- 有哪些文件被修改了
- 是否有文件还没提交

### 7.3 切换到 `main` 并更新最新代码

```bash
git checkout main
git pull origin main
```

### 7.4 创建自己的分支

分支命名格式建议统一为：

- `feature-姓名-功能`
- `fix-姓名-问题`

例如：

```bash
git checkout -b feature-zhangsan-login
```

如果这个分支以前已经建过，就不用重复创建，直接切换：

```bash
git checkout feature-zhangsan-login
```

### 7.5 在自己的分支上写代码

现在你就可以直接开发了。

开发过程中，可以随时查看状态：

```bash
git status
```

### 7.6 开发完成后提交代码

先把修改加入暂存区：

```bash
git add .
```

然后提交：

```bash
git commit -m "feat: 完成登录功能"
```

### 7.7 把分支推送到 GitHub

第一次推送这个分支时：

```bash
git push -u origin 你的分支名
```

例如：

```bash
git push -u origin feature-zhangsan-login
```

以后继续推送这个分支时：

```bash
git push
```

## 8. 提交信息怎么写

不要写这种提交信息：

- `改了一下`
- `更新`
- `123`

请尽量写清楚改了什么。

推荐格式：

- `feat:` 新功能
- `fix:` 修复问题
- `docs:` 文档修改
- `refactor:` 重构代码
- `test:` 测试相关

示例：

```bash
git commit -m "feat: 添加串口数据读取模块"
git commit -m "fix: 修复预测结果为空的问题"
git commit -m "docs: 更新README说明"
```

## 9. 已经在自己的分支上时怎么开发

如果终端像这样：

```bash
yikuz@Laptop MINGW64 /d/xxx/guoxin_4 (feature-huangfuwei-d)
```

括号里的 `feature-huangfuwei-d` 就表示你当前已经在这个分支上。

这时你可以直接：

1. 修改代码
2. `git add .`
3. `git commit -m "..."`
4. `git push`

## 10. VS Code 里怎么开发

### 10.1 打开项目

打开 VS Code，选择：

`文件 -> 打开文件夹`

然后选择项目目录。

### 10.2 看当前分支

打开后看 VS Code 左下角，如果显示你的分支名，比如：

```txt
feature-huangfuwei-d
```

说明你就在这个分支上开发。

### 10.3 修改代码并保存

直接打开文件编辑即可，保存后 VS Code 会标记哪些文件被改过。

### 10.4 提交代码

可以用两种方式。

方式一：使用 VS Code 左侧的“源代码管理”

- 查看改动文件
- 输入提交说明
- 点击提交
- 点击同步或推送

方式二：在 VS Code 终端里输入命令

```bash
git add .
git commit -m "feat: 完成某功能"
git push
```

## 11. 常用命令速查

```bash
git status
git checkout main
git pull origin main
git checkout -b 分支名
git checkout 分支名
git add .
git commit -m "feat: xxx"
git push -u origin 分支名
git push
git log --oneline
```

## 12. 常见问题

### 12.1 为什么 `git commit` 提示 no changes added to commit

说明你改了文件，但还没有执行 `git add .`。

正确顺序：

```bash
git add .
git commit -m "说明"
```

### 12.2 为什么 `git add.` 报错

因为命令写错了。

错误写法：

```bash
git add.
```

正确写法：

```bash
git add .
```

注意 `add` 和 `.` 中间必须有空格。

### 12.3 为什么 `git push` 被拒绝

如果出现 `non-fast-forward`，说明远程分支有别人新提交的代码，而你本地还没有同步。

先执行：

```bash
git pull --rebase origin 你的分支名
```

如果处理成功，再执行：

```bash
git push
```

### 12.4 什么叫冲突

如果两个人同时修改了同一段代码，Git 无法自动决定保留谁的内容，就会出现冲突。

冲突时文件里可能会出现：

```txt
<<<<<<< HEAD
你的代码
=======
别人的代码
>>>>>>> xxx
```

处理方法：

1. 删除这些标记
2. 保留正确代码
3. 保存文件
4. 执行：

```bash
git add .
git commit -m "fix: 解决合并冲突"
```

如果不会处理，先联系组长，不要乱删乱推。

### 12.5 什么是 Fast-forward

如果合并时看到：

```bash
Fast-forward
```

说明没有冲突，Git 直接把主分支移动到新的提交位置即可。这属于正常且顺利的合并。

## 13. 不要随便用的命令

下面这几个命令先不要自己乱用：

```bash
git reset --hard
git push -f
git rebase
```

原因：

- 可能覆盖掉自己的代码
- 可能影响别人的提交
- 新手很容易把提交历史弄乱

如果确实需要使用，先联系组长。

## 14. 每次开发前后你该做什么

### 开发前

```bash
git checkout main
git pull origin main
git checkout 你的分支名
```

### 开发后

```bash
git add .
git commit -m "feat: 本次完成的内容"
git push
```

## 15. 最后提醒

请大家记住这几条：

1. 不要直接改 `main`
2. 一定在自己的分支开发
3. 开始前先同步最新代码
4. 提交说明写清楚
5. 推送失败先看报错，不要慌
6. 看不懂报错时，及时联系组长

如果你照着这份文档操作，已经足够完成小组日常 Git 协作。
