/////////////////////////////////////////////////////////////
// Created by: Synopsys DC Ultra(TM) in wire load mode
// Version   : O-2018.06-SP1
// Date      : Mon Sep  1 21:10:56 2025
/////////////////////////////////////////////////////////////


module mult_7x7_seq ( clk, in, w, out );
  input [6:0] in;
  input [6:0] w;
  output [13:0] out;
  input clk;
  wire   n123, n124, n125, n126, n127, n128, n129, n130, n131, n132, n133,
         n134, n135, n136, n137, n138, n139, n140, n141, n142, n143, n144,
         n145, n146, n147, n148, n149, n150, n151, n152, n153, n154, n155,
         n156, n157, n158, n159, n160, n161, n162, n163, n164, n165, n166,
         n167, n168, n169, n170, n171, n172, n173, n174, n175, n176, n177,
         n178, n179, n180, n181, n182, n183, n184, n185, n186, n187, n188,
         n189, n190, n191, n192, n193, n194, n195, n196, n197, n198, n199,
         n200, n201, n202, n203, n204, n205, n206, n207, n208, n209, n210,
         n211, n212, n213, n214, n215, n216, n217, n218, n219, n220, n221,
         n222, n223, n224, n225, n226, n227, n228, n229, n230, n231, n232,
         n233, n234, n235, n236, n237, n238, n239, n240, n241, n242, n243,
         n244, n245, n246, n247, n248, n249, n250, n251, n252, n253, n254,
         n255, n256, n257, n258, n259, n260, n261, n262, n263, n264, n265,
         n266;
  wire   [6:0] in_reg;
  wire   [6:0] w_reg;

  DFFHQNx1_ASAP7_75t_R \in_reg_reg[4]  ( .D(n139), .CLK(clk), .QN(in_reg[4])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[3]  ( .D(n138), .CLK(clk), .QN(in_reg[3])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[2]  ( .D(n137), .CLK(clk), .QN(in_reg[2])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[1]  ( .D(n136), .CLK(clk), .QN(in_reg[1])
         );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[5]  ( .D(n134), .CLK(clk), .QN(w_reg[5]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[4]  ( .D(n133), .CLK(clk), .QN(w_reg[4]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[3]  ( .D(n132), .CLK(clk), .QN(w_reg[3]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[2]  ( .D(n131), .CLK(clk), .QN(w_reg[2]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[1]  ( .D(n130), .CLK(clk), .QN(w_reg[1]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[0]  ( .D(n129), .CLK(clk), .QN(w_reg[0]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[13]  ( .D(n128), .CLK(clk), .QN(out[13]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[12]  ( .D(n142), .CLK(clk), .QN(out[12]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[11]  ( .D(n143), .CLK(clk), .QN(out[11]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[10]  ( .D(n144), .CLK(clk), .QN(out[10]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[9]  ( .D(n145), .CLK(clk), .QN(out[9]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[8]  ( .D(n146), .CLK(clk), .QN(out[8]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[7]  ( .D(n147), .CLK(clk), .QN(out[7]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[6]  ( .D(n127), .CLK(clk), .QN(out[6]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[5]  ( .D(n126), .CLK(clk), .QN(out[5]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[4]  ( .D(n148), .CLK(clk), .QN(out[4]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[3]  ( .D(n125), .CLK(clk), .QN(out[3]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[2]  ( .D(n124), .CLK(clk), .QN(out[2]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[1]  ( .D(n123), .CLK(clk), .QN(out[1]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[0]  ( .D(n149), .CLK(clk), .QN(out[0]) );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[6]  ( .D(n141), .CLK(clk), .QN(in_reg[6])
         );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[5]  ( .D(n140), .CLK(clk), .QN(in_reg[5])
         );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[6]  ( .D(n135), .CLK(clk), .QN(w_reg[6]) );
  AOI22xp33_ASAP7_75t_R U151 ( .A1(in_reg[6]), .A2(w_reg[1]), .B1(in_reg[5]), 
        .B2(w_reg[2]), .Y(n152) );
  OAI21xp33_ASAP7_75t_R U152 ( .A1(n164), .A2(n163), .B(n162), .Y(n188) );
  AOI22xp33_ASAP7_75t_R U153 ( .A1(in_reg[4]), .A2(w_reg[4]), .B1(w_reg[3]), 
        .B2(in_reg[5]), .Y(n171) );
  OAI21xp33_ASAP7_75t_R U154 ( .A1(n124), .A2(n232), .B(n148), .Y(n222) );
  OAI21xp33_ASAP7_75t_R U155 ( .A1(n211), .A2(n210), .B(n227), .Y(n145) );
  OAI21xp33_ASAP7_75t_R U156 ( .A1(n230), .A2(n229), .B(n149), .Y(n144) );
  OAI22xp33_ASAP7_75t_R U157 ( .A1(n261), .A2(n260), .B1(n259), .B2(n258), .Y(
        n262) );
  INVxp33_ASAP7_75t_R U158 ( .A(w[6]), .Y(n135) );
  INVxp33_ASAP7_75t_R U159 ( .A(in[5]), .Y(n140) );
  INVxp33_ASAP7_75t_R U160 ( .A(in[6]), .Y(n141) );
  INVxp33_ASAP7_75t_R U161 ( .A(in[3]), .Y(n138) );
  INVxp33_ASAP7_75t_R U162 ( .A(in[2]), .Y(n137) );
  INVxp33_ASAP7_75t_R U163 ( .A(in[1]), .Y(n136) );
  INVxp33_ASAP7_75t_R U164 ( .A(in[4]), .Y(n139) );
  INVxp33_ASAP7_75t_R U165 ( .A(w[5]), .Y(n134) );
  INVxp33_ASAP7_75t_R U166 ( .A(w[4]), .Y(n133) );
  INVxp33_ASAP7_75t_R U167 ( .A(w[3]), .Y(n132) );
  INVxp33_ASAP7_75t_R U168 ( .A(w[2]), .Y(n131) );
  INVxp33_ASAP7_75t_R U169 ( .A(w[1]), .Y(n130) );
  INVxp33_ASAP7_75t_R U170 ( .A(w[0]), .Y(n129) );
  NAND2xp33_ASAP7_75t_R U171 ( .A(w_reg[4]), .B(in_reg[3]), .Y(n125) );
  NAND4xp25_ASAP7_75t_R U172 ( .A(in_reg[6]), .B(in_reg[5]), .C(w_reg[2]), .D(
        w_reg[1]), .Y(n127) );
  INVxp33_ASAP7_75t_R U173 ( .A(n125), .Y(n177) );
  INVxp33_ASAP7_75t_R U174 ( .A(in_reg[4]), .Y(n150) );
  INVxp33_ASAP7_75t_R U175 ( .A(in_reg[1]), .Y(n164) );
  OAI221xp5_ASAP7_75t_R U176 ( .A1(in_reg[4]), .A2(in_reg[1]), .B1(n150), .B2(
        n164), .C(w_reg[3]), .Y(n160) );
  NAND3xp33_ASAP7_75t_R U177 ( .A(n160), .B(in_reg[6]), .C(w_reg[0]), .Y(n151)
         );
  A2O1A1Ixp33_ASAP7_75t_R U178 ( .A1(w_reg[0]), .A2(in_reg[6]), .B(n160), .C(
        n151), .Y(n166) );
  INVxp33_ASAP7_75t_R U179 ( .A(n127), .Y(n153) );
  NOR2xp33_ASAP7_75t_R U180 ( .A(n153), .B(n152), .Y(n165) );
  NAND2xp33_ASAP7_75t_R U181 ( .A(in_reg[4]), .B(w_reg[2]), .Y(n154) );
  HAxp5_ASAP7_75t_R U182 ( .A(n165), .B(n154), .SN(n167) );
  INVxp33_ASAP7_75t_R U183 ( .A(n167), .Y(n155) );
  HAxp5_ASAP7_75t_R U184 ( .A(n166), .B(n155), .SN(n176) );
  HAxp5_ASAP7_75t_R U185 ( .A(n176), .B(n125), .SN(n178) );
  NAND2xp33_ASAP7_75t_R U186 ( .A(in_reg[5]), .B(w_reg[1]), .Y(n156) );
  HAxp5_ASAP7_75t_R U187 ( .A(n178), .B(n156), .SN(n203) );
  NAND2xp33_ASAP7_75t_R U188 ( .A(w_reg[6]), .B(in_reg[1]), .Y(n157) );
  HAxp5_ASAP7_75t_R U189 ( .A(n203), .B(n157), .SN(n158) );
  NAND2xp33_ASAP7_75t_R U190 ( .A(n177), .B(n158), .Y(n204) );
  OAI21xp33_ASAP7_75t_R U191 ( .A1(n177), .A2(n158), .B(n204), .Y(n147) );
  NAND2xp33_ASAP7_75t_R U192 ( .A(w_reg[5]), .B(in_reg[4]), .Y(n124) );
  NAND2xp33_ASAP7_75t_R U193 ( .A(in_reg[6]), .B(w_reg[3]), .Y(n126) );
  INVxp33_ASAP7_75t_R U194 ( .A(n126), .Y(n159) );
  NAND3xp33_ASAP7_75t_R U195 ( .A(n159), .B(in_reg[5]), .C(w_reg[4]), .Y(n148)
         );
  A2O1A1Ixp33_ASAP7_75t_R U196 ( .A1(in_reg[5]), .A2(w_reg[4]), .B(n159), .C(
        n148), .Y(n232) );
  HAxp5_ASAP7_75t_R U197 ( .A(n124), .B(n232), .SN(n123) );
  NAND2xp33_ASAP7_75t_R U198 ( .A(in_reg[4]), .B(w_reg[3]), .Y(n163) );
  INVxp33_ASAP7_75t_R U199 ( .A(n160), .Y(n161) );
  NAND3xp33_ASAP7_75t_R U200 ( .A(in_reg[6]), .B(w_reg[0]), .C(n161), .Y(n162)
         );
  INVxp33_ASAP7_75t_R U201 ( .A(n188), .Y(n175) );
  NAND3xp33_ASAP7_75t_R U202 ( .A(in_reg[4]), .B(w_reg[2]), .C(n165), .Y(n169)
         );
  NAND2xp33_ASAP7_75t_R U203 ( .A(n167), .B(n166), .Y(n168) );
  NAND2xp33_ASAP7_75t_R U204 ( .A(n169), .B(n168), .Y(n186) );
  NAND3xp33_ASAP7_75t_R U205 ( .A(w_reg[2]), .B(in_reg[6]), .C(n127), .Y(n173)
         );
  NAND4xp25_ASAP7_75t_R U206 ( .A(in_reg[4]), .B(w_reg[3]), .C(in_reg[5]), .D(
        w_reg[4]), .Y(n194) );
  INVxp33_ASAP7_75t_R U207 ( .A(n194), .Y(n170) );
  NOR2xp33_ASAP7_75t_R U208 ( .A(n171), .B(n170), .Y(n192) );
  NAND2xp33_ASAP7_75t_R U209 ( .A(w_reg[5]), .B(in_reg[3]), .Y(n172) );
  HAxp5_ASAP7_75t_R U210 ( .A(n192), .B(n172), .SN(n195) );
  HAxp5_ASAP7_75t_R U211 ( .A(n173), .B(n195), .SN(n187) );
  INVxp33_ASAP7_75t_R U212 ( .A(n187), .Y(n174) );
  HAxp5_ASAP7_75t_R U213 ( .A(n186), .B(n174), .SN(n189) );
  HAxp5_ASAP7_75t_R U214 ( .A(n175), .B(n189), .SN(n182) );
  NAND2xp33_ASAP7_75t_R U215 ( .A(n177), .B(n176), .Y(n180) );
  NAND3xp33_ASAP7_75t_R U216 ( .A(in_reg[5]), .B(w_reg[1]), .C(n178), .Y(n179)
         );
  NAND2xp33_ASAP7_75t_R U217 ( .A(n180), .B(n179), .Y(n181) );
  NAND2xp33_ASAP7_75t_R U218 ( .A(n182), .B(n181), .Y(n185) );
  INVxp33_ASAP7_75t_R U219 ( .A(n181), .Y(n183) );
  HAxp5_ASAP7_75t_R U220 ( .A(n183), .B(n182), .SN(n200) );
  NAND3xp33_ASAP7_75t_R U221 ( .A(w_reg[6]), .B(n200), .C(in_reg[2]), .Y(n184)
         );
  NAND2xp33_ASAP7_75t_R U222 ( .A(n185), .B(n184), .Y(n225) );
  NAND2xp33_ASAP7_75t_R U223 ( .A(n187), .B(n186), .Y(n191) );
  NAND2xp33_ASAP7_75t_R U224 ( .A(n189), .B(n188), .Y(n190) );
  NAND2xp33_ASAP7_75t_R U225 ( .A(n191), .B(n190), .Y(n212) );
  INVxp33_ASAP7_75t_R U226 ( .A(n212), .Y(n197) );
  NAND3xp33_ASAP7_75t_R U227 ( .A(w_reg[5]), .B(n192), .C(in_reg[3]), .Y(n193)
         );
  NAND2xp33_ASAP7_75t_R U228 ( .A(n194), .B(n193), .Y(n216) );
  NAND3xp33_ASAP7_75t_R U229 ( .A(w_reg[2]), .B(n195), .C(in_reg[6]), .Y(n196)
         );
  AND2x2_ASAP7_75t_R U230 ( .A(n127), .B(n196), .Y(n215) );
  HAxp5_ASAP7_75t_R U231 ( .A(n123), .B(n215), .SN(n217) );
  HAxp5_ASAP7_75t_R U232 ( .A(n216), .B(n217), .SN(n213) );
  HAxp5_ASAP7_75t_R U233 ( .A(n197), .B(n213), .SN(n214) );
  NAND2xp33_ASAP7_75t_R U234 ( .A(in_reg[3]), .B(w_reg[6]), .Y(n198) );
  HAxp5_ASAP7_75t_R U235 ( .A(n214), .B(n198), .SN(n226) );
  INVxp33_ASAP7_75t_R U236 ( .A(n226), .Y(n199) );
  HAxp5_ASAP7_75t_R U237 ( .A(n225), .B(n199), .SN(n211) );
  INVxp33_ASAP7_75t_R U238 ( .A(n200), .Y(n202) );
  NAND3xp33_ASAP7_75t_R U239 ( .A(n202), .B(w_reg[6]), .C(in_reg[2]), .Y(n201)
         );
  A2O1A1Ixp33_ASAP7_75t_R U240 ( .A1(in_reg[2]), .A2(w_reg[6]), .B(n202), .C(
        n201), .Y(n206) );
  NAND3xp33_ASAP7_75t_R U241 ( .A(w_reg[6]), .B(in_reg[1]), .C(n203), .Y(n205)
         );
  NAND2xp33_ASAP7_75t_R U242 ( .A(n205), .B(n204), .Y(n208) );
  NAND2xp33_ASAP7_75t_R U243 ( .A(n206), .B(n208), .Y(n209) );
  INVxp33_ASAP7_75t_R U244 ( .A(n206), .Y(n207) );
  HAxp5_ASAP7_75t_R U245 ( .A(n208), .B(n207), .SN(n264) );
  NAND3xp33_ASAP7_75t_R U246 ( .A(w_reg[5]), .B(in_reg[2]), .C(n264), .Y(n263)
         );
  NAND2xp33_ASAP7_75t_R U247 ( .A(n209), .B(n263), .Y(n210) );
  NAND2xp33_ASAP7_75t_R U248 ( .A(n211), .B(n210), .Y(n227) );
  NAND2xp33_ASAP7_75t_R U249 ( .A(n213), .B(n212), .Y(n241) );
  NAND3xp33_ASAP7_75t_R U250 ( .A(in_reg[3]), .B(w_reg[6]), .C(n214), .Y(n240)
         );
  NAND2xp33_ASAP7_75t_R U251 ( .A(n241), .B(n240), .Y(n224) );
  NOR2xp33_ASAP7_75t_R U252 ( .A(n215), .B(n123), .Y(n220) );
  INVxp33_ASAP7_75t_R U253 ( .A(n216), .Y(n218) );
  NOR2xp33_ASAP7_75t_R U254 ( .A(n218), .B(n217), .Y(n219) );
  NOR2xp33_ASAP7_75t_R U255 ( .A(n220), .B(n219), .Y(n249) );
  AND2x2_ASAP7_75t_R U256 ( .A(w_reg[5]), .B(in_reg[5]), .Y(n221) );
  NAND4xp25_ASAP7_75t_R U257 ( .A(w_reg[5]), .B(in_reg[6]), .C(in_reg[5]), .D(
        w_reg[4]), .Y(n259) );
  A2O1A1Ixp33_ASAP7_75t_R U258 ( .A1(w_reg[4]), .A2(in_reg[6]), .B(n221), .C(
        n259), .Y(n231) );
  HAxp5_ASAP7_75t_R U259 ( .A(n222), .B(n231), .SN(n236) );
  HAxp5_ASAP7_75t_R U260 ( .A(n249), .B(n236), .SN(n223) );
  NAND3xp33_ASAP7_75t_R U261 ( .A(in_reg[4]), .B(n223), .C(w_reg[6]), .Y(n251)
         );
  A2O1A1Ixp33_ASAP7_75t_R U262 ( .A1(in_reg[4]), .A2(w_reg[6]), .B(n223), .C(
        n251), .Y(n239) );
  HAxp5_ASAP7_75t_R U263 ( .A(n224), .B(n239), .SN(n230) );
  NAND2xp33_ASAP7_75t_R U264 ( .A(n226), .B(n225), .Y(n228) );
  NAND2xp33_ASAP7_75t_R U265 ( .A(n228), .B(n227), .Y(n229) );
  NAND2xp33_ASAP7_75t_R U266 ( .A(n230), .B(n229), .Y(n149) );
  O2A1O1Ixp33_ASAP7_75t_R U267 ( .A1(n124), .A2(n232), .B(n148), .C(n231), .Y(
        n244) );
  NAND3xp33_ASAP7_75t_R U268 ( .A(in_reg[6]), .B(w_reg[5]), .C(n259), .Y(n233)
         );
  HAxp5_ASAP7_75t_R U269 ( .A(n244), .B(n233), .SN(n245) );
  INVxp33_ASAP7_75t_R U270 ( .A(n245), .Y(n235) );
  NAND3xp33_ASAP7_75t_R U271 ( .A(n235), .B(in_reg[5]), .C(w_reg[6]), .Y(n234)
         );
  A2O1A1Ixp33_ASAP7_75t_R U272 ( .A1(w_reg[6]), .A2(in_reg[5]), .B(n235), .C(
        n234), .Y(n254) );
  INVxp33_ASAP7_75t_R U273 ( .A(n236), .Y(n250) );
  NAND2xp33_ASAP7_75t_R U274 ( .A(in_reg[4]), .B(w_reg[6]), .Y(n237) );
  MAJIxp5_ASAP7_75t_R U275 ( .A(n249), .B(n250), .C(n237), .Y(n238) );
  XOR2xp5_ASAP7_75t_R U276 ( .A(n254), .B(n238), .Y(n243) );
  A2O1A1Ixp33_ASAP7_75t_R U277 ( .A1(n241), .A2(n240), .B(n239), .C(n149), .Y(
        n242) );
  NAND2xp33_ASAP7_75t_R U278 ( .A(n243), .B(n242), .Y(n255) );
  OAI21xp33_ASAP7_75t_R U279 ( .A1(n243), .A2(n242), .B(n255), .Y(n143) );
  NAND3xp33_ASAP7_75t_R U280 ( .A(in_reg[6]), .B(n244), .C(w_reg[5]), .Y(n247)
         );
  NAND3xp33_ASAP7_75t_R U281 ( .A(in_reg[5]), .B(w_reg[6]), .C(n245), .Y(n246)
         );
  NAND2xp33_ASAP7_75t_R U282 ( .A(n247), .B(n246), .Y(n257) );
  INVxp33_ASAP7_75t_R U283 ( .A(w_reg[6]), .Y(n258) );
  INVxp33_ASAP7_75t_R U284 ( .A(n259), .Y(n248) );
  AOI32xp33_ASAP7_75t_R U285 ( .A1(w_reg[6]), .A2(n259), .A3(in_reg[6]), .B1(
        n258), .B2(n248), .Y(n260) );
  HAxp5_ASAP7_75t_R U286 ( .A(n257), .B(n260), .SN(n266) );
  OR2x2_ASAP7_75t_R U287 ( .A(n250), .B(n249), .Y(n252) );
  NAND2xp33_ASAP7_75t_R U288 ( .A(n252), .B(n251), .Y(n253) );
  NAND2xp33_ASAP7_75t_R U289 ( .A(n254), .B(n253), .Y(n256) );
  NAND2xp33_ASAP7_75t_R U290 ( .A(n256), .B(n255), .Y(n265) );
  INVxp33_ASAP7_75t_R U291 ( .A(n257), .Y(n261) );
  AOI21xp33_ASAP7_75t_R U292 ( .A1(n266), .A2(n265), .B(n262), .Y(n128) );
  A2O1A1Ixp33_ASAP7_75t_R U293 ( .A1(in_reg[2]), .A2(w_reg[5]), .B(n264), .C(
        n263), .Y(n146) );
  HAxp5_ASAP7_75t_R U294 ( .A(n266), .B(n265), .SN(n142) );
endmodule

